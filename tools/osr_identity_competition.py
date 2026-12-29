"""Post-score discrimination with name and competitor set separated.

Runs on the scoring side, after all blind tables and actual decisions exist.
Only anonymous aggregate counts and device-weighted summaries leave this process.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path("runs")
RUN = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r130"
ATTRACTION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r131"
PROJECTIVE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r132"
BANDS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r133"
CONDITIONAL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r134"
ENVELOPE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r135"
DIRECTIONAL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r136"
COHORT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r137"
BIVARIATE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r138"
SELECTION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r139"
READOUT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r140"
ALTERNATE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r141"
AGGREGATE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r142"
DIFFICULTY = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r143"
RELIABILITY = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r144"
PRECISION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r145"
TANGENT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r146"
AXIS_UPDATE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r147"
THREE_STATE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r166"
PREDICTIVE_TAIL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r167"
RENEWAL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r168"
COUPLED = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r169"
PROJECTED = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r170"
SCALE_PRIOR = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r171"
VIEW_CONDITIONAL = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r172"
SHOT_SPREAD = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r173"
ENROLLMENT_SELECTION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r174"
CONDITIONAL_CHOICE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r175"
EXCLUDED_CLAIM = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r176"
DISJOINT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r177"
SCATTER = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r178"
REPEATABILITY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r179"
ERROR_SELECTION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r180"
TRANSIENT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r181"
OSCILLATOR = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r183"
CARRIER = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r184"
TILT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r185"
COHERENCE = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r186"
ENVELOPE_MEMORY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r187"
INTEGRAL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r188"
POOL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r189"
BISPECTRUM = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r190"
HAAR = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r191"
ORBITCOV = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r192"
MATCHED = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r193"
TEMPORAL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r194"
PILOT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r195"
FINITE_FIELD = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r196"
FIELD_GP = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r197"
MATRIXGP = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r198"
INNOVATION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r199"
RELATION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r200"
PREQUENTIAL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r201"
ASSOCIATION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r202"
WITHIN_CLOCK = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r203"
PROTECTED_COHORT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r204"
BIRTH_WITNESS = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r205"
CONDITIONAL_BIRTH = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r206"
RANK_GATE = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r207"
INITIAL_HEAD = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r208"
OLD_SPACE = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r209"
SUPPORT_SPAN = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r210"
CROSS_VIEW = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r211"
DELETION_LIKELIHOOD = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r212"
ARRIVAL_ERRORS = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r213"
MATCHED_SELECTION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r214"
JOINT_HISTORY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r215"
ENTRY_COHORT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r216"
PAIRED_REVISION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r217"
SPHERICAL_IDENTITY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r218"
TANGENT_IDENTITY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r219"
CONDITIONAL_ALIGNMENT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r221"
ORBIT_RADIUS = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r222"
SET_LOGISTIC = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r223"
PROJECTED_ROSTER = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r224"
IMPOSTOR_PRECISION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r225"
ROSTER_SIGNATURE = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r226"
EDGE_COUPLING = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r227"
NESTED_TILT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r229"
ANGULAR_MEMBER = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r231"
PREQUENTIAL_MIX = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r232"
TWO_SCATTER = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r233"
PACKET_PRECISION = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r234"
PRIOR_ARRIVAL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r235"
BALANCED_GALLERY = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r236"
COMPONENT_AGREEMENT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
COMPONENT_TAIL = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r239"
COMPONENT_PEAK = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r240"
GROUP_RISK = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r241"
GROUP_TRANSPORT = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r242"
DELAYED_GROUP = ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r243"
COMPLEMENT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r165"
ALTERNATIVE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r164"
NOMINATION = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r163"
ASSIGNMENT = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r162"
ANCHORS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r161"
PAGR = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r160"
FACTORIZED = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r159"
FORWARD = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r158"
RAMP = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r157"
INFLUENCE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r156"
MONOTONE = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r155"
HARD_PAIRS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r154"
MEMBERSHIP = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r153"
RANK = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r152"
OFFSETS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r151"
ANGULAR = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r150"
RANDOM_EFFECTS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r149"
COMPONENTS = ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r148"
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


PAIRED_DRAWS=False


@lru_cache(maxsize=72)
def resampling_weights(size,side):
    """One fixed 5,000-draw device sample per side and size, shared across contrasts."""
    rng=np.random.default_rng([2026092701,size,side])
    sample=rng.multinomial(size,np.ones(size)/size,5000)/size
    sample.flags.writeable=False
    return sample


def bootstrap(diff,rng):
    """Resample identities separately on each side. Reuse paired scores for the contrast."""
    m,n=diff.shape
    if PAIRED_DRAWS:
        a=resampling_weights(m,0)
        b=resampling_weights(n,1)
    else:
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


def original_contrast(n,ids,names,nominated):
    """A later experiment may omit the R133 column. Use its frozen predictions."""
    with np.load(BANDS/f"osr/pred-{n}.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids) and np.array_equal(f["y"],nominated)
        assert f["names"].tolist()==names and str(f["split"])==f"osr-crop24-r97-k5-c{n}"
        return f["score"][:,f["arms"].tolist().index("locked_contrast")]


def repeated_errors(n,y,days,p,scores,arms,reference="locked_contrast",*,baseline=None):
    """Freeze baseline cross-day false-accept pairs. Condition on the same R88 names."""
    ref=(scores[:,arms.index(reference)] if baseline is None else baseline)>=0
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


def necessary_errors(edges,hit):
    """Only a certificate, not an optimizer. No policy or individual rows are returned."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    k,u=edges.shape
    all_cap,hit_cap=k//10,k//50
    forced=(edges.sum(0)>all_cap)|(edges[hit].sum(0)>hit_cap)
    rem=edges[:,~forced]
    def match(matrix):
        if not matrix.any():
            return 0
        return int((maximum_bipartite_matching(csr_matrix(matrix),perm_type="column")>=0).sum())
    a,b=match(rem),match(rem[hit])
    fa=int(forced.sum()+max(0,a-all_cap,b-hit_cap))
    assert 0<=fa<=u
    return dict(known=k,unknown=u,known_budget=all_cap,correct_budget=hit_cap,
                edges=int(edges.sum()),forced=int(forced.sum()),all_matching=a,hit_matching=b,
                min_fa=fa,max_reject=1.-fa/u,target_fa=u//10)


def dominance(n,y,p,frames,arms):
    """Any monotone rule accepting a dominated known record must accept its dominator."""
    known=y<n
    same=p[known,None]==p[~known][None,:]
    hit=p[known]==y[known]
    original=("conditional","absolute","plane_margin")
    groups=[original[:2],original]
    if "vmf_band" in arms:
        groups.extend([original+("bands",),original+("vmf_band",),original+("bands","vmf_band")])
    if "innovation" in arms:
        groups.extend([original+("innovation",),original+("strongest",),
                       original+("innovation","strongest"),original+("innovation","strongest","other_profile")])
    for cols in groups:
        all_edges=np.ones_like(same)
        history=same.copy()
        for k in SIZES:
            if k>n:
                break
            s=frames[k][1]
            # Use the current name on every earlier prefix where this name existed.
            valid=p<k
            idx=np.flatnonzero(valid)
            for key in cols:
                t=np.zeros(len(y))
                t[idx]=frames[k][0][idx,p[idx],arms.index(key)]
                le=t[known,None]<=t[~known][None,:]
                history &= le
                if k==n:
                    assert np.array_equal(t,s[:,arms.index(key)])
                    all_edges &= le
        for scope,graph in (("pooled",all_edges),("same_name",same&all_edges),("same_name_history",history)):
            yield dict(n=n,features="+".join(cols),scope=scope,**necessary_errors(graph,hit))


def activation(n,y,p,frames,arms,modes,rules):
    """Group exposure under the frozen R134 control. Bounds are recovered from supports only."""
    ii=arms.index
    upper_any=np.zeros(len(y),bool)
    lower_any=upper_any.copy()
    for k in SIZES:
        if k>n:
            break
        rows=np.flatnonzero(p<k)
        a=frames[k][0][rows,p[rows]]
        ref=a[:,ii("conditional")]
        debit=ref-a[:,ii("upper")]
        credit=a[:,ii("lower")]-ref
        assert np.all(debit>=0) and np.all(credit>=0)
        assert np.allclose(a[:,ii("dual")],ref-debit+credit)
        upper_any[rows] |= debit>0
        lower_any[rows] |= credit>0
    cut,scale=rules[4:].reshape(2,-1)
    # The rule vector does not include the two leading plane controls.
    ia,ic=modes.index("absolute"),modes.index("conditional")
    assert len(modes)==len(cut)
    w=np.exp(-a[:,ii("absolute")]*scale[ia]-cut[ia])
    g=np.exp(ref*scale[ic]+cut[ic])*w
    assert np.array_equal(w>rules[0],debit>0) and np.array_equal(g<rules[1],credit>0)
    accepted=lambda key:a[:,ii("locked_"+key)]>=0
    old=accepted("conditional")
    assert not (accepted("upper")&~old).any() and not (old&~accepted("lower")).any()
    for label,group in (("correct",y==p),("wrong",(y<n)&(p!=y)),("unknown",y>=n)):
        for was in (False,True):
            mask=group&(old==was)
            count=lambda flag:int((mask&flag).sum())
            yield dict(n=n,group=label,was_accepted=was,count=int(mask.sum()),
                       upper_current=count(debit>0),lower_current=count(credit>0),
                       upper_any=count(upper_any),lower_any=count(lower_any),
                       median_w=float(np.median(w[mask])) if mask.any() else None,
                       median_g=float(np.median(g[mask])) if mask.any() else None,
                       **{key:count(accepted(key)) for key in
                          ("upper","lower","dual","relative","recentered","relative_recentered")})


def fluctuations(n,days,table,arms,modes,rule):
    """Restore raw scales only for same-packet adjustments with candidate coefficient one."""
    cut,scale=rule
    assert len(modes)==len(cut)
    for mode in ("conditional","centered","mean","strongest","innovation","rotated","opposite","between"):
        j=modes.index(mode)
        x=table[:,:,arms.index(mode)]*scale[j]+cut[j]
        byday=np.stack([x[d] for d in days])  # day, transmitter, packet, name
        true=byday[:,:n].diagonal(axis1=1,axis2=3).transpose(0,2,1)
        for group,start in (("all_unknown",n),("permanent",26)):
            foreign=byday[:,start:]
            own=true.mean(2)
            unknown=foreign.mean(2)
            yield dict(n=n,arm=mode,group=group,
                       true_var=float(true.var(2,ddof=1).mean()),
                       unknown_var=float(foreign.var(2,ddof=1).mean()),
                       true_shift=float(np.abs(own[0]-own[1]).mean()),
                       unknown_shift=float(np.abs(unknown[0]-unknown[1]).mean()),
                       gap=float(own.mean()-unknown.mean()))


def cofluctuation(n,days,table,arms,modes,rule):
    """Compare the same six enrolled names and ten permanent devices as the library grows."""
    cut,scale=rule
    def raw(key):
        j=modes.index(key)
        x=table[:,:,arms.index(key)]*scale[j]+cut[j]
        return np.stack([x[d] for d in days])
    value=raw("centered")
    predicted=value-raw("innovation")
    assert np.allclose(value+predicted,raw("opposite"),atol=1.e-8)
    allnames=np.arange(n)
    for group,i,j in (("genuine",allnames,allnames),("original",allnames[:6],allnames[:6]),
                      ("original_vs_permanent",np.repeat(np.arange(26,36),6),np.tile(np.arange(6),10)),
                      ("permanent",np.repeat(np.arange(26,36),n),np.tile(allnames,10))):
        def within(x):
            v=x.transpose(0,1,3,2)[:,i,j,:]
            return v-v.mean(-1,keepdims=True)
        a,b=within(value),within(predicted)
        for label,ix in (("both",slice(None)),("first",slice(0,1)),("second",slice(1,2))):
            x,z=a[ix],b[ix]
            def moment(left,right):
                return (left*right).sum(-1)/(x.shape[-1]-1)
            var=float(moment(x,x).mean())
            estimate=float(moment(z,z).mean())
            cov=moment(x,z)
            after=float(moment(x-z,x-z).mean())
            assert abs(after-var-estimate+2*cov.mean())<1.e-8
            yield dict(n=n,group=group,days=label,cells=int(cov.size),positive=int((cov>0).sum()),
                       before=var,after=after,estimate=estimate,covariance=float(cov.mean()),
                       correlation=float(cov.mean()/np.sqrt(var*estimate)) if var*estimate>0 else None)


def selected_moments(n,days,table,arms,modes,rule,y,p):
    """Compare enrollment mixtures, named trials and the actual frozen nominations."""
    cut,scale=rule[12:].reshape(2,-1)
    def raw(key):
        j=modes.index(key)
        return table[:,:,arms.index(key)]*scale[j]+cut[j]
    v=raw("centered")
    assert np.allclose(v,raw("matched"))
    x=np.stack((v,v-raw("innovation")),axis=-1)
    mu=rule[:4].reshape(2,2)
    cov=rule[4:12].reshape(2,2,2)
    def describe(key,label,count,center,s):
        denom=np.sqrt(s[0,0]*s[1,1])
        return dict(n=n,group=key,days=label,count=count,v=float(center[0]),d=float(center[1]),
                    var_v=float(s[0,0]),var_d=float(s[1,1]),covariance=float(s[0,1]),
                    correlation=float(s[0,1]/denom) if denom>0 else None)
    for j,label in enumerate(("support_genuine","support_foreign")):
        yield describe(label,"support",5*n*(n-1),mu[j],cov[j])
    for t,idx in (("both",np.stack(days)),("first",np.stack(days[:1])),("second",np.stack(days[1:]))):
        k=idx[:,:n].ravel()
        u=idx[:,n:].ravel()
        hit=k[y[k]==p[k]]
        miss=k[y[k]!=p[k]]
        rows=(("genuine",x[k,y[k]]),("unknown_all",x[u].reshape(-1,2)),("hit",x[hit,p[hit]]),
              ("miss",x[miss,p[miss]]),("unknown_selected",x[u,p[u]]))
        for label,a in rows:
            if len(a)>1:
                yield describe(label,t,len(a),a.mean(0),np.cov(a.T,ddof=0))
    for label,a in (("genuine",x[np.stack(days)[:,:n],np.arange(n)[None,:,None]]),
                    ("unknown_all",x[np.stack(days)[:,n:]].transpose(0,1,3,2,4))):
        centered=(a-a.mean(-2,keepdims=True)).reshape(-1,2)
        yield describe(label,"within",len(centered),a.reshape(-1,2).mean(0),np.cov(centered.T,ddof=0))


def proxy_diagnostics(n,days,table,arms,rule,y,p,proposal="proxy_pair"):
    """Compare proxy nominations to R88 only after the actual claims were scored."""
    old_modes=("contrast","conditional","absolute","centered","innovation","matched",
               "single","pooled","diagonal","joint_qda","reversed","given_other")
    cut,scale=rule[12:12+2*len(old_modes)].reshape(2,-1)
    def raw(key):
        j=old_modes.index(key)
        return table[:,:,arms.index(key)]*scale[j]+cut[j]
    v=raw("centered")
    best=v.argmax(1)
    other=np.broadcast_to(v.max(1,keepdims=True),v.shape).copy()
    other[np.arange(len(y)),best]=np.partition(v,-2,axis=1)[:,-2]
    x=np.stack((v,v-raw("innovation"),other),axis=-1)
    pair=table[:,:,arms.index(proposal)]+1./n
    assert pair.min()>-1.e-10 and np.allclose(pair.sum(1),1.)
    def top(key):
        s=table[:,:,arms.index(key)]
        win=s==s.max(1,keepdims=True)
        return win/win.sum(1,keepdims=True)
    soft=top(proposal)
    hard=top("proxy_center")
    for day,ix in (("both",np.stack(days)),("first",np.stack(days[:1])),("second",np.stack(days[1:]))):
        k=ix[:,:n].ravel()
        u=ix[:,n:].ravel()
        for label,i in (("known",k),("hit",k[p[k]==y[k]]),("miss",k[p[k]!=y[k]]),("unknown",u)):
            if not len(i):
                continue
            q=p[i]
            nominated=x[i,q].mean(0)
            weighted=(x[i]*pair[i,:,None]).sum(1).mean(0)
            yield dict(n=n,days=day,group=label,count=len(i),v=float(nominated[0]),
                       d=float(nominated[1]),other=float(nominated[2]),proxy_v=float(weighted[0]),
                       proxy_d=float(weighted[1]),proxy_other=float(weighted[2]),
                       mass=float(pair[i,q].mean()),absent=float((pair[i,q]<1.e-12).mean()),
                       agree_pair=float(soft[i,q].mean()),agree_center=float(hard[i,q].mean()),
                       correct_pair=float(soft[i,y[i]].mean()) if label!="unknown" else None,
                       correct_center=float(hard[i,y[i]].mean()) if label!="unknown" else None)


def aggregate_audit(n,y,days,frames,arms,rule,modes,out):
    """Exact algebra and a decomposition of selection by transmitter and day."""
    table,actual,_,p=frames[n]
    cut,scale=rule[12:].reshape(2,-1)
    def restore(key):
        j=modes.index(key)
        return table[:,:,arms.index(key)]*scale[j]+cut[j]
    residual=restore("uniform")-restore("mean_other")-restore("dispersion")
    assert np.max(abs(residual))<1.e-8
    g=table[:,:,arms.index("log_background")]
    w=table[:,:,arms.index("log_fit")]
    total=g+w
    expected=((total.sum(1,keepdims=True)-total)/(n-1)-rule[4])*rule[5]
    assert np.max(abs(expected-restore("mean_other")))<1.e-8
    before=table[:,:,arms.index("locked_conditional")]
    for name in ("rank_mean","rank_uniform","rank_paired"):
        a=table[:,:,arms.index(name)]
        assert np.array_equal(a>=0,before>=0) and np.array_equal(a[a>=0],before[before>=0])
        out["invariants"].append(dict(n=n,arm=name,decisions=a.size,accepted=int((a>=0).sum()),
                changed=int((a!=before).sum()),flips=int(((a>=0)!=(before>=0)).sum()),
                max_error=float(np.max(abs(residual))),mean_error=float(np.max(abs(expected-restore("mean_other"))))))
    keys=("mean_other","uniform","median","trim_peak","dispersion","peak","within",
          "background","ratio_pool","paired","locked_conditional","locked_mean_other","rank_mean")
    composition(n,y,days,arms,actual,p,keys,out)


def composition(n,y,days,arms,actual,p,keys,out):
    for label,ix in (("all",np.stack(days)),("first",np.stack(days[:1])),("second",np.stack(days[1:]))):
        k=ix[:,:n]
        u=ix[:,n:].ravel()
        miss=y[k]!=p[k]
        count=miss.sum(-1)
        if not count.sum():
            continue
        for key in keys:
            s=actual[:,arms.index(key)]
            neg=np.sort(s[u])
            # Conditional AUC is a mean of per-query percentiles against the same unknowns.
            ranks=(np.searchsorted(neg,s[k],"left")+np.searchsorted(neg,s[k],"right"))/(2.*len(neg))
            overall=ranks.mean()
            cell=(ranks.mean(-1)*count).sum()/count.sum()
            observed=ranks[miss].mean()
            out["composition"].append(dict(n=n,days=label,arm=key,count=int(count.sum()),
                overall=float(overall),matched_cells=float(cell),observed=float(observed),
                composition=float(cell-overall),within=float(observed-cell)))


def alternative_audit(n,y,days,frames,arms,pairs,out):
    """Freeze nominations. Condition on mistakes without rebalancing TX after selection."""
    table,actual,_,p=frames[n]
    baseline=arms.index("locked_conditional")
    rng=np.random.default_rng(141+n)
    aggregate="locked_mean_other" in arms
    controls=(("locked_mean_other","locked_uniform","locked_trim_peak","current_mean",
               "rank_mean","rank_uniform","rank_paired") if aggregate else
              ("locked_confirmed","locked_uniform","locked_displaced","current_confirmed"))
    for name in controls:
        arm=arms.index(name)
        s=table[:,:,arm]
        if not name.startswith("rank_"):
            assert np.all(s>=table[:,:,baseline])
        added=(actual[:,arm]>=0)&(actual[:,baseline]<0)
        k=SIZES.index(n)
        count=reopened=0
        if k:
            before=frames[SIZES[k-1]][0][:,:,arm]
            now=s[:,:before.shape[1]]
            count=now.size
            reopened=int(((before<0)&(now>=0)).sum())
            if name.startswith("locked_"):
                assert np.all(now<=before)
        out["changes"].append(dict(n=n,arm=name,added_hit=int((added&(y==p)).sum()),
              added_miss=int((added&(y<n)&(y!=p)).sum()),added_unknown=int((added&(y>=n)).sum()),
              retained=int((actual[:,baseline]>=0).sum()),checked=count,reopened=reopened))
    for key,ix in (("all",np.concatenate(days,axis=1)),("first",days[0]),("second",days[1])):
        enrolled=ix[:n]
        missed=p[enrolled]!=y[enrolled]
        rows=enrolled[missed]
        if not len(rows):
            continue
        retrieval=("conditional","log_background","log_fit") if aggregate else (
                   "conditional","raw_local","restored_local","joint_name")
        for arm in retrieval:
            scores=table[rows,:,arms.index(arm)].copy()
            j=np.arange(len(scores))
            scores[j,p[rows]]=-np.inf
            truth=scores[j,y[rows]]
            top=scores==scores.max(1,keepdims=True)
            correct=top[j,y[rows]]/top.sum(1)
            opened=(actual[rows,arms.index(controls[0])]>=0)&(actual[rows,baseline]<0)
            out["alternatives"].append(dict(n=n,days=key,arm=arm,misses=len(rows),
                 top=float(correct.mean()),rank=float(1+(scores>truth[:,None]).sum(1).mean()),
                 opened=int(opened.sum()),opened_correct=float(correct[opened].sum())))
        condition_pairs(n,y,enrolled,missed,ix,actual,arms,pairs,out["miss_pairs"],rng,key)
    # Attribute changes in tie-aware ordering to pairs with and without new admissions.
    def pairwise(s):
        d=s[y<n,None]-s[y>=n][None,:]
        return (d>0)+.5*(d==0)
    s=actual[:,baseline]
    for key in controls:
        z=actual[:,arms.index(key)]
        diff=pairwise(z)-pairwise(s)
        added=(z>=0)&(s<0)
        for kind,mask in (("hit",p[y<n]==y[y<n]),("miss",p[y<n]!=y[y<n])):
            for left in (False,True):
                for right in (False,True):
                    use=np.ix_(mask&(added[y<n]==left),added[y>=n]==right)
                    changes=diff[use]
                    out["rank_shift"].append(dict(n=n,arm=key,kind=kind,added_known=left,
                       added_unknown=right,comparisons=int(changes.size),net=float(changes.sum()),
                       contribution=float(changes.sum()/diff.size)))


def condition_pairs(n,y,enrolled,missed,ix,actual,arms,pairs,result,rng,key):
    rows=enrolled[missed]
    # Each TX keeps its number of misses, including zero, during paired resampling.
    counts=missed.sum(1)
    a=rng.multinomial(n,np.full(n,1./n),5000)
    b=rng.multinomial(36-n,np.full(36-n,1./(36-n)),5000)/(36-n)
    mass=a@counts
    def matrix(name):
        s=actual[:,arms.index(name)]
        diff=s[rows,None,None]-s[ix[n:]][None,:,:]
        ranks=((diff>0)+.5*(diff==0)).mean(2)
        accum=np.zeros((n,36-n))
        np.add.at(accum,y[rows],ranks)
        return accum
    matrices={k:matrix(k) for pair in pairs for k in pair}
    for left,right in pairs:
        v,w=matrices[left],matrices[right]
        delta=((a@(v-w))*b).sum(1)
        lo,hi=np.quantile(delta[mass>0]/mass[mass>0],[.025,.975])
        to_auc=lambda g:float(g.sum(0).mean()/len(rows))
        result.append(dict(n=n,days=key,arm=left,control=right,misses=len(rows),
               auc=to_auc(v),reference=to_auc(w),delta=to_auc(v-w),lo=float(lo),hi=float(hi),
               draws=int((mass>0).sum())))


def difficulty_audit(n,y,days,frames,arms,rule,record,pairs,out):
    """Separate composition, device-day quality and held nominee performance."""
    table,actual,_,p=frames[n]
    keys=("mean_other","quality","raw_quality","restored_quality","residual","raw_residual",
          "restored_residual","reverse_residual","conditional","adjusted","locked_conditional",
          "locked_mean_other","locked_correct_both","locked_residual","locked_restored_residual")
    composition(n,y,days,arms,actual,p,keys,out)
    aux=record["aux_modes"]
    intercept,sd=rule[-2*(len(aux)+3):].reshape(2,-1)
    def raw(key):
        j=3+aux.index(key)
        return table[:,:,arms.index(key)]*sd[j]+intercept[j]
    b=table[:,:,arms.index("mean_other")]*rule[24]+rule[13]
    assert abs(record["aux_shift"][3]-record["mean_shift"][1])<1.e-9
    for head in ("","raw_","restored_"):
        q=raw(head+"quality")
        assert np.ptp(q,axis=1).max()<1.e-10 and np.allclose(b-q,raw(head+"residual"),atol=1.e-9)
        i=np.arange(len(y))
        score=b[i,p]
        estimate=q[:,0]
        for label,ix in (("all",np.stack(days)),("first",np.stack(days[:1])),("second",np.stack(days[1:]))):
            for group,sel in (("known",ix[:,:n]),("unknown",ix[:,n:])):
                def center(x):
                    z=x[sel]
                    return (z-z.mean(2,keepdims=True)).ravel()
                a,t=center(score),center(estimate)
                v,e=a@a,t@t
                out["difficulty"].append(dict(n=n,arm=head+"quality",days=label,group=group,
                    correlation=float((a@t)/np.sqrt(v*e)) if v*e>0 else None,
                    group_var=float(a.var()),estimate_var=float(t.var()),residual_var=float((a-t).var()),
                    reduction=float(1-(a-t).var()/a.var()) if v>0 else None))
    rng=np.random.default_rng(143+n)
    for key,ix in (("all",np.concatenate(days,axis=1)),("first",days[0]),("second",days[1])):
        enrolled=ix[:n]
        miss=p[enrolled]!=y[enrolled]
        for topic,sel in (("miss_pairs",miss),("hit_pairs",~miss)):
            if sel.any():
                condition_pairs(n,y,enrolled,sel,ix,actual,arms,pairs,out[topic],rng,key)
    for row in out["hit_pairs"]:
        if row["n"]==n:
            row["hits"]=row.pop("misses")


def quality_matches(n,y,p,day,scene,q,scores,names):
    """Pair only frozen predictions. Balance unknown TX within each known observation."""
    positive=np.flatnonzero(y<n)
    negative=np.flatnonzero(y>=n)
    labels=np.unique(y[negative])
    close_limit=1.
    groups=("day_scene","nearest","close","same_overlap")
    sums=np.zeros((len(groups),len(positive),len(names)+1))
    counts=np.zeros((len(groups),len(positive)),int)
    for tx in labels:
        other=negative[y[negative]==tx]
        same=(day[positive,None]==day[other])&(scene[positive,None]==scene[other])
        dist=np.sqrt(np.mean((q[positive,None]-q[other])**2,axis=2))
        best=np.where(same,dist,np.inf).min(1)
        valid=np.isfinite(best)
        close=best<=close_limit
        i,j=np.nonzero(same)
        if not len(i):
            continue
        delta=scores[positive[i]]-scores[other[j]]
        result=np.column_stack(((delta>0)+.5*(delta==0),dist[i,j]))
        cell=np.zeros_like(sums[0])
        np.add.at(cell,i,result)
        cell/=np.maximum(1,same.sum(1,keepdims=True))
        nearest=np.zeros_like(cell)
        match=dist[i,j]==best[i]
        np.add.at(nearest,i[match],result[match])
        nearest/=np.maximum(1,np.bincount(i[match],minlength=len(positive)))[:,None]
        for k,(value,mask) in enumerate(((cell,valid),(nearest,valid),(nearest,close),(cell,close))):
            sums[k,mask]+=value[mask]
            counts[k,mask]+=1
    for kind,choose in (("known",np.ones(len(positive),bool)),("hit",p[positive]==y[positive]),
                        ("miss",p[positive]!=y[positive])):
        for k,group in enumerate(groups):
            use=choose&(counts[k]>0)
            if not use.any():
                continue
            mean=(sums[k,use]/counts[k,use,None]).mean(0)
            for name,score in zip(names,mean[:-1]):
                yield dict(n=n,role=kind,group=group,arm=name,matched_auc=float(score),
                           eligible=int(choose.sum()),matched=int(use.sum()),unknown_devices=len(labels),
                           probe_device_pairs=int(counts[k,use].sum()),mean_distance=float(mean[-1]))


def support_directions(fields,record):
    """Compare each registered projector to same/other TX on the four other positions."""
    n=len(fields)
    tones=np.r_[-26:0,1:27]
    a,b,c=np.moveaxis(fields[:,:,:,tones%4!=0,:].astype(np.complex128),-1,0)
    u,v=(a-b)/np.sqrt(2.),(a+b-2*c)/np.sqrt(6.)
    energy=abs(u)**2+abs(v)**2
    inner=u*v.conj()*np.sqrt(2.)
    p=np.stack((abs(u)**2,abs(v)**2,inner.real,inner.imag),axis=-1)
    p=np.divide(p,energy[...,None],out=np.zeros_like(p),where=energy[...,None]>0)
    floor=np.stack([np.median(np.delete(abs(u)**2,i,axis=-1),axis=-1) for i in range(40)],axis=-1)/np.log(2.)
    z=np.maximum(np.divide(energy,floor,out=np.zeros_like(floor),where=floor>0)-2.,0.)
    t=np.maximum(z,1.e-3)
    rho=np.where(z<1.e-3,z*(1./3.-z/12.+z*z/60.-z**3/360.),1.-2.*(1.+np.expm1(-t)/t)/t)
    rho=np.where(floor>0,rho,(energy>0).astype(float))
    assert np.allclose(rho.mean((0,1,3)),record["rho_mean"],atol=1.e-9)
    own=(p.sum(1,keepdims=True)-p)/4.
    rest=(own.sum(0,keepdims=True)-own)/(n-1)
    same=(p*own).sum(-1)
    foreign=(p*rest).sum(-1)
    for j,path in enumerate(("raw","restored")):
        value=rho[:,:,j]
        for band,mask in (("all",value>=0),("low",value<1./3),("mid",(value>=1./3)&(value<2./3)),
                          ("high",value>=2./3)):
            if not mask.any():
                continue
            pos=same[:,:,j][mask]
            neg=foreign[:,:,j][mask]
            late=p[:,:,j,:,1][mask]
            yield dict(n=n,path=path,band=band,count=int(mask.sum()),rho=float(value[mask].mean()),
                       late_fraction=float(late.mean()),same=float(pos.mean()),foreign=float(neg.mean()),
                       gap=float((pos-neg).mean()))



def axis_changes(n,y,table,actual,arms,p):
    direct=table[:,:,arms.index("conditional")]
    mapped=table[:,:,arms.index("isometry")]
    error=float(np.max(abs(direct-mapped)))
    assert error<1.e-6
    control=actual[:,arms.index("locked_conditional")]>=0
    assert np.array_equal(control,actual[:,arms.index("locked_isometry")]>=0)
    for key in ("locked_fisher","locked_tangent","locked_blend","locked_tangent_fisher",
                "locked_radial","locked_scrambled","locked_fisher_moved",
                "locked_fisher_union","locked_tangent_union"):
        accept=actual[:,arms.index(key)]>=0
        reference="locked_mean_other" if key.endswith("union") else "locked_conditional"
        original=actual[:,arms.index(reference)]>=0
        for label,group in (("hit",y==p),("miss",(y<n)&(y!=p)),("unknown",y>=n)):
            yield dict(n=n,arm=key,control=reference,role=label,count=int(group.sum()),max_error=error,
                old=int((group&original).sum()),new=int((group&accept).sum()),
                gained=int((group&~original&accept).sum()),lost=int((group&original&~accept).sum()))



def axis_flow(n,y,frames,arms,out):
    """Separate axis-only changes from all other updates at the identical current claim."""
    if n==SIZES[0]:
        return
    k=SIZES[SIZES.index(n)-1]
    before=frames[k][0]
    table,actual,_,p=frames[n]
    def col(t,key):
        return t[:,:k,arms.index(key)]
    current=col(table,"tangent_link")
    old_axis=col(table,"prior_shared_link")
    past=col(before,"tangent_link")
    prev=col(before,"axis_update")
    updated=col(table,"axis_update")
    fixed=col(table,"locked_tangent")
    delta=current-old_axis
    assert np.allclose(updated,np.minimum(current,prev+delta),atol=1.e-10)
    assert np.all(updated<=current+1.e-10)
    assert np.array_equal(table[:,k:,arms.index("axis_update")],table[:,k:,arms.index("tangent_link")])
    assert np.all(fixed<=col(before,"locked_tangent"))
    assert not ((prev<0)&(updated>=0)&(delta<=0)).any()
    names=np.arange(k)[None,:]
    tx=y[:,None]
    chosen=p[:,None]==names
    groups={"all_old_names":np.ones_like(chosen),"old_true":tx==names,
            "initial_true":(tx==names)&(tx<6),"permanent_all":np.broadcast_to(tx>=26,chosen.shape),
            "nominated":chosen,"nominated_hit":chosen&(tx==names),"nominated_miss":chosen&(tx!=names)&(tx<n),
            "nominated_unknown":chosen&(tx>=n),"nominated_permanent":chosen&(tx>=26),
            "unchanged_nomination":chosen&(frames[k][3][:,None]==names)}
    for label,mask in groups.items():
        if not mask.any():
            continue
        def count(a,b):
            return int((mask&(a<0)&(b>=0)).sum())
        def change(a,b):
            return float(np.abs((a-b)[mask]).mean())
        out["axis_flow"].append(dict(n=n,previous=k,group=label,count=int(mask.sum()),
            axis_change=change(current,old_axis),rest_change=change(old_axis,past),
            overall_change=change(current,past),axis_open=count(old_axis,current),
            axis_close=count(current,old_axis),rest_open=count(past,old_axis),
            rest_close=count(old_axis,past),all_open=count(past,current),all_close=count(current,past),
            reopened=count(prev,updated),closed=count(updated,prev),added=count(fixed,updated),
            removed=count(updated,fixed)))
    for name in ("axis_update","reverse_update","relax_only","tighten_only","stable_update",
                 "union_update","locked_birth","locked_first","locked_stable","locked_prior_shared"):
        reference="locked_tangent_union" if name=="union_update" else "locked_tangent"
        a=actual[:,arms.index(name)]>=0
        b=actual[:,arms.index(reference)]>=0
        for role,mask in (("hit",y==p),("miss",(y<n)&(y!=p)),("unknown",y>=n),("permanent",y>=26)):
            out["axis_pairs"].append(dict(n=n,arm=name,control=reference,role=role,count=int(mask.sum()),
                    new=int((mask&a).sum()),old=int((mask&b).sum()),gained=int((mask&a&~b).sum()),
                    lost=int((mask&~a&b).sum())))



def predictive_terms(n,y,p,table,arms,rule,day,*,angular=False):
    """Recover unstandardized log densities and decompose their variation at the frozen nominee."""
    direct=arms[arms.index("contrast"):arms.index("mean_other")]
    cut,scale=rule[-2*len(direct):].reshape(2,-1)
    def raw(k):
        i=direct.index(k)
        return table[:,:,arms.index(k)]*scale[i]+cut[i]
    columns=("mean_direction","shape") if angular else ("cross_term","probe_term","prototype_term")
    labels=("direction","shape") if angular else ("cross","probe","prototype")
    terms=np.stack([raw(k) for k in columns],axis=-1)
    total=raw("angular" if angular else "predictive")
    error=abs(total-terms.sum(2)).max()
    assert error<1.e-7 and (angular or np.ptp(terms[:,:,2],axis=0).max()<1.e-8)
    selected=terms[np.arange(len(y)),p]
    rows=[]
    for label in ["all",*sorted(set(day))]:
        keep=np.ones(len(y),bool) if label=="all" else day==label
        for role,mask in (("known",y<n),("hit",y==p),("miss",(y<n)&(y!=p)),("unknown",y>=n)):
            a=selected[keep&mask]
            s=a.sum(1)
            e=a-a.mean(0)
            cov=(e.T@(s-s.mean()))/len(a)
            assert np.isclose(cov.sum(),s.var())
            for i,key in enumerate(labels):
                rows.append(dict(n=n,subset=str(label),role=role,term=key,count=len(s),
                    mean=float(a[:,i].mean()),sd=float(a[:,i].std()),total_mean=float(s.mean()),
                    total_sd=float(s.std()),positive=int((s>=0).sum()),covariance=float(cov[i]),
                    error=float(error)))
    return rows


def deletion_effect(n,y,p,actual,arms,day,out):
    """Measure the removed contribution and the actual decision changes on the same packets."""
    def value(k):
        return actual[:,arms.index(k)]
    a,b=value("all_views"),value("nonleading")
    assert np.allclose(a,.5*(value("all_conditional")+value("flat")))
    assert np.allclose(b,.5*(value("drop_conditional")+value("drop_tangent")))
    assert np.array_equal(value("clipped"),np.minimum(a,b))
    assert np.array_equal(value("boost"),np.maximum(a,b))
    limit=np.log(n/(n-1))
    delta=np.stack([value("drop_conditional")-value("all_conditional"),value("drop_tangent")-value("flat")],1)
    assert (delta<=limit+1.e-10).all()
    mass=1.-np.exp(delta-limit)
    assert np.all((mass>=-1.e-10)&(mass<=1.))
    full=value("locked_all_views")>=0
    drop=value("locked_nonleading")>=0
    clipped=value("locked_clipped")>=0
    assert np.array_equal(clipped,full&drop)
    for label in ["all",*sorted(set(day))]:
        keep=np.ones(len(y),bool) if label=="all" else day==label
        for group,role in (("known",y<n),("hit",y==p),("miss",(y<n)&(y!=p)),
                           ("unknown",y>=n),("permanent",y>=26)):
            for scope,test in (("all",keep),("rejected",keep&(value("locked_tangent")<0))):
                m=role&test
                if not m.any():
                    continue
                out.append(dict(n=n,role=group,subset=str(label),scope=scope,count=int(m.sum()),
                    raised=int((m&(b>a)).sum()),lowered=int((m&(b<a)).sum()),upper_bound=float(limit),
                    delta=float((b-a)[m].mean()),median=float(np.median((b-a)[m])),
                    mass_conditional=float(mass[m,0].mean()),mass_tangent=float(mass[m,1].mean()),
                    opened=int((m&(a<0)&(b>=0)).sum()),closed=int((m&(a>=0)&(b<0)).sum()),
                    full=int((full&m).sum()),drop=int((drop&m).sum()),both=int((clipped&m).sum()),
                    only_full=int((m&full&~drop).sum()),only_drop=int((m&~full&drop).sum())))


def rejected_pairs(n,y,p,actual,arms,day,pairs,out,seed,*,reference="locked_tangent",accepted=False):
    """On packets rejected by the frozen reference, resample identities on both sides."""
    rng=np.random.default_rng(seed+n)
    rejected=actual[:,arms.index(reference)]<0
    if accepted:
        rejected=~rejected
    for key in ["all",*sorted(set(day))]:
        mask=rejected if key=="all" else rejected&(day==key)
        for role,test in (("hit",p==y),("miss",p!=y),("known",y<n)):
            pos=np.flatnonzero(mask&test&(y<n))
            neg=np.flatnonzero(mask&(y>=n))
            if not len(pos) or not len(neg):
                continue
            nc=np.bincount(y[pos],minlength=n)
            uc=np.bincount(y[neg]-n,minlength=36-n)
            a=rng.multinomial(n,np.full(n,1./n),5000)
            b=rng.multinomial(36-n,np.full(36-n,1./(36-n)),5000)
            mass=(a@nc)*(b@uc)
            valid=mass>0
            device=y[pos,None]*(36-n)+(y[neg]-n)
            cells={}
            for name in set(k for pair in pairs for k in pair):
                v=actual[:,arms.index(name)]
                gap=v[pos,None]-v[neg]
                cells[name]=np.bincount(device.ravel(),weights=((gap>0)+.5*(gap==0)).ravel(),
                    minlength=n*(36-n)).reshape(n,36-n)
            for left,right in pairs:
                l,r=cells[left],cells[right]
                samples=((a@(l-r))*b).sum(1)[valid]/mass[valid]
                lo,hi=np.quantile(samples,[.025,.975])
                out.append(dict(n=n,role=role,subset=str(key),arm=left,control=right,known=len(pos),
                    unknown=len(neg),auc=float(l.sum()/device.size),reference=float(r.sum()/device.size),
                    delta=float((l-r).sum()/device.size),lo=float(lo),hi=float(hi),draws=len(samples)))


def proxy_rejections(n,y,p,actual,arms,day,margin,name,out):
    base=actual[:,arms.index("locked_tangent")]<0
    local=actual[:,arms.index("tangent_link")]<0
    simulated=margin<0
    for label in ["all",*sorted(set(day))]:
        subset=np.ones(len(y),bool) if label=="all" else day==label
        for role,test in (("known",y<n),("hit",y==p),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
            m=subset&test
            if not m.any():
                continue
            for decision,ref in (("history",base),("current",local)):
                r=m&ref
                a=m&~ref
                auc=None
                if r.any() and a.any():
                    delta=margin[a,None]-margin[r]
                    auc=float(((delta>0)+.5*(delta==0)).mean())
                out.append(dict(n=n,role=role,subset=str(label),decision=decision,count=int(m.sum()),
                     agreement=float((name[m]==p[m]).mean()),actual=int(r.sum()),proxy=int(simulated[m].sum()),
                     true_reject=int((r&simulated).sum()),false_reject=int((a&simulated).sum()),auc=auc))


def member_audit(n,y,p,proxy,actual,arms,record,day):
    """Post-score member rescues, separately for correct nominees, mistakes, and unknowns."""
    i=np.arange(len(y))
    above=(proxy>proxy[i,p,None]).sum(1)
    tied=(proxy==proxy[i,p,None]).sum(1)
    peaks=(proxy==proxy.max(1,keepdims=True))
    known=y<n
    true=np.zeros(len(y))
    true[known]=peaks[i[known],y[known]]/peaks[known].sum(1)
    base=actual[:,arms.index("locked_tangent")]>=0
    rows=[]
    for name in [k.removeprefix("current_") for k in arms if k.startswith("current_")]:
        s=actual[:,arms.index(name)]
        current=actual[:,arms.index("current_"+name)]>=0
        locked=actual[:,arms.index("locked_"+name)]>=0
        assert np.array_equal(current,base|(s>=0))
        local=actual[:,arms.index("tangent_link")]>=0
        # A previous member rescue and a current local hit may jointly satisfy
        # every stage even when the latest member evidence is negative.
        assert not (base&~locked).any() and not (locked&~(local|(s>=0))).any()
        for label in ["all",*sorted(set(day))]:
            keep=np.ones(len(y),bool) if label=="all" else day==label
            unknown=s[keep&~known&~base]
            for role,mask in (("known",known),("hit",y==p),("miss",known&(y!=p)),
                              ("unknown",~known),("permanent",y>=26)):
                m=keep&mask
                if not m.any():
                    continue
                z=m&~base
                auc=None
                if role in ("known","hit","miss") and z.any() and len(unknown):
                    diff=s[z,None]-unknown
                    auc=float(((diff>0)+.5*(diff==0)).mean())
                rows.append(dict(n=n,arm=name,role=role,subset=str(label),count=int(m.sum()),
                    base_rejected=int(z.sum()),added=int((z&current).sum()),locked_added=int((z&locked).sum()),
                    only_current=int((m&~locked&current).sum()),only_locked=int((m&locked&~current).sum()),
                    rejected_auc=auc,
                    support_first=record["true_top"],rank_mass_first=record["rank_mass"][0],
                    true_first=float(true[m].mean()) if role not in ("unknown","permanent") else None,
                    nominee_first=float(((above[m]==0)/tied[m]).mean())))
    return rows


def proxy_audit(n,y,p,proxy,actual,arms,day):
    """Check the same blind rank lookup for each nominee, then split by truth-side roles."""
    i=np.arange(len(y))
    above=(proxy>proxy[i,p,None]).sum(1)
    ties=(proxy==proxy[i,p,None]).sum(1)
    share=(above==0)/ties
    rank=1.+above+.5*(ties-1)
    rows=[]
    for name in ("angular","tangent","conditional"):
        def val(prefix):
            return actual[:,arms.index(prefix+"_"+name)]
        base=val("offset")
        penalty=base-val("rank")
        fixed=base-val("always")
        assert np.ptp(fixed)<1.e-8 and np.allclose(base-val("first"),share*fixed,atol=1.e-8)
        for label in ["all",*sorted(set(day))]:
            keep=np.ones(len(y),bool) if label=="all" else day==label
            for role,mask in (("hit",y==p),("miss",(y<n)&(y!=p)),("unknown",y>=n),
                              ("initial_hit",(y==p)&(y<6)),("permanent",y>=26)):
                ix=keep&mask
                if not ix.any():
                    continue
                rows.append(dict(n=n,arm=name,subset=str(label),role=role,count=int(ix.sum()),
                    top1=float(share[ix].mean()),top3=float(np.minimum(1.,np.maximum(3.-above[ix],0.)/ties[ix]).mean()),
                    mean_rank=float(rank[ix].mean()),mean_before=float(base[ix].mean()),
                    mean_after=float(val("rank")[ix].mean()),penalty=float(penalty[ix].mean()),
                    penalty_sd=float(penalty[ix].std()),top_effect=float(fixed[ix].mean()),
                    closed=int(((base>=0)&(val("rank")<0)&ix).sum()),
                    opened=int(((base<0)&(val("rank")>=0)&ix).sum())))
    return rows


def comparison_path(table,nominees,first,fixed):
    """Exact permutation means for the unknown side, without drawing random candidate names."""
    n=table.shape[-1]
    stop,start=(6,26) if fixed else (n,n)
    A=table[:stop].reshape(-1,n)
    B=table[start:].reshape(-1,n)
    labels=np.repeat(np.arange(stop),table.shape[1])
    p,r=nominees[:stop].ravel(),nominees[start:].ravel()
    pi,ri=first[:stop].ravel(),first[start:].ravel()
    i,j=np.arange(len(A)),np.arange(len(B))
    truth=A[i,labels]
    def win(x,b):
        ordered=np.sort(b)
        return (ordered.searchsorted(x,"left")+ordered.searchsorted(x,"right"))/(2.*len(b))
    def auc(x,b):
        return float(win(x,b).mean())
    by_name=np.column_stack([win(truth,col) for col in B.T])
    same=by_name[i,labels].mean()
    uniform6=by_name[:,:6].mean()
    uniform=by_name.mean()
    independent=by_name.mean(0)@(np.bincount(r,minlength=n)/len(r))
    selected=auc(truth,B[j,r])
    actual=auc(A[i,p],B[j,r])
    return dict(panel="fixed" if fixed else "stage",positives=len(A),negatives=len(B),
            same=float(same),uniform6=float(uniform6),uniform=float(uniform),
            independent=float(independent),selected=selected,actual=actual,
            between6=float(uniform6-same),growth=float(uniform-uniform6),
            frequency=float(independent-uniform),coupling=float(selected-independent),
            missed=float(actual-selected),first_nominees=auc(A[i,pi],B[j,ri]),
            max6=auc(A[:,:6].max(1),B[:,:6].max(1)),max_all=auc(A.max(1),B.max(1)),
            changed_pos=float((p!=pi).mean()),changed_neg=float((r!=ri).mean()))


def rejection_shares(past,delta):
    """Exact Shapley values of the indicator that the named margin crosses below zero."""
    from math import comb
    m=delta.shape[1]
    keys=np.arange(2**m)
    active=((keys[:,None]>>np.arange(m))&1)
    reject=(past[:,None]+delta@active.T<0).astype(float)
    result=[]
    for i in range(m):
        ids=keys[active[:,i]==0]
        weights=np.array([1./(m*comb(m-1,int(q))) for q in active[ids].sum(1)])
        result.append((reject[:,ids+(1<<i)]-reject[:,ids])@weights)
    shares=np.column_stack(result)
    assert np.allclose(shares.sum(1),reject[:,-1]-reject[:,0],atol=1.e-10)
    return shares


def components(n,y,frames,arms,out,parts,delta):
    k=SIZES[SIZES.index(n)-1]
    past=frames[k][0][:,:,arms.index("tangent_link")]
    table,actual,_,p=frames[n]
    current=table[:,:k,arms.index("tangent_link")]
    assert delta.shape==(*past.shape,len(parts)) and np.allclose(current-past,delta.sum(-1),atol=1.e-8)
    shares=rejection_shares(past.ravel(),delta.reshape(-1,len(parts))).reshape(delta.shape)
    names=np.arange(k)[None,:]
    tx=y[:,None]
    chosen=p[:,None]==names
    hit=chosen&(tx==names)
    permanent=chosen&(tx>=26)
    loss=(past>=0)&(current<0)
    restored=(past<0)&(current>=0)
    groups={"all_old_names":np.ones_like(chosen),"old_true":tx==names,"initial_true":(tx==names)&(tx<6),
            "nominated":chosen,"nominated_hit":hit,"nominated_miss":chosen&(tx!=names)&(tx<n),
            "nominated_unknown":chosen&(tx>=n),"nominated_permanent":permanent,
            "hit_lost":hit&loss,"permanent_closed":permanent&loss,
            "both_hit":hit&(frames[k][3][:,None]==names),"same_name":chosen&(frames[k][3][:,None]==names)}
    for label,mask in groups.items():
        if not mask.any():
            continue
        a,b=past[mask],current[mask]
        closed=int(loss[mask].sum())
        opened=int(restored[mask].sum())
        assert np.isclose(shares[mask].sum(),closed-opened)
        for i,part in enumerate(parts):
            v=delta[mask,i]
            out["components"].append(dict(n=n,previous=k,group=label,count=len(a),part=part,
                average=float(v.mean()),median=float(np.median(v)),absolute=float(abs(v).mean()),
                total_delta=float((b-a).mean()),closed=closed,opened=opened,
                alone_closed=int(((a>=0)&(a+v<0)).sum()),alone_opened=int(((a<0)&(a+v>=0)).sum()),
                recovered=int(((a>=0)&(b<0)&(b-v>=0)).sum()),
                share=float(shares[mask,i].sum())))
    for name in [arm for arm in arms if arm.startswith("locked_")]:
        a=actual[:,arms.index(name)]>=0
        b=actual[:,arms.index("locked_tangent")]>=0
        for role,mask in (("hit",y==p),("miss",(y<n)&(y!=p)),("unknown",y>=n),("permanent",y>=26),
                          ("old_hit",(y==p)&(p<k)),("new_hit",(y==p)&(p>=k)),
                          ("old_permanent",(y>=26)&(p<k)),("new_permanent",(y>=26)&(p>=k))):
            out["component_pairs"].append(dict(n=n,arm=name,control="locked_tangent",role=role,
                count=int(mask.sum()),new=int((mask&a).sum()),old=int((mask&b).sum()),
                gained=int((mask&a&~b).sum()),lost=int((mask&~a&b).sum())))


def reliability_audit(n,y,days,day,scene,frames,arms,record,pairs,out):
    table,actual,_,p=frames[n]
    cols=("raw_drift","raw_leak","raw_ratio","restored_drift","restored_leak","restored_ratio")
    q=table[:,:,[arms.index(k) for k in cols]]
    assert (np.ptp(q,axis=1)==0).all()
    scale=np.asarray(record["quality_scale"])
    assert np.all(scale>0)
    names=("conditional","mean_other","quality","raw_quality","restored_quality","residual","constant",
           "coupled","rotated","claim_only","others_only","miss_only","hit_only","locked_conditional",
           "locked_mean_other","locked_correct_both","locked_constant","locked_coupled","locked_coupled_union")
    if "precision" in arms:
        names=("conditional","precision","query_weight","support_weight","population","moved",
               "inverted","raw_weight","restored_weight","shrunk","shrunk_moved","energy",
               "locked_conditional","locked_precision","locked_mean_other","locked_precision_union")
    if "fisher" in arms:
        names=("conditional","tangent","radial","phase_plane","tangent_moved","whiten","fisher",
               "uncorrected","trace_only","orientation","fisher_moved","scrambled","tangent_fisher",
               "radial_fisher","blend","locked_conditional","locked_fisher","locked_tangent",
               "locked_mean_other","locked_fisher_union","locked_tangent_union")
    if "axis_update" in arms:
        names=("conditional","tangent","birth","first","prior","stable","jackknife","prior_shared",
               "locked_conditional","locked_tangent","locked_birth","locked_first","locked_stable",
               "axis_update","stable_update","reverse_update","locked_tangent_union","union_update")
    if "locked_smoothed" in arms:
        names=("locked_tangent","locked_conditional","locked_mean_other","locked_tangent_union",
               "axis_update","locked_smoothed","smoothed","locked_fixed_base","locked_smooth_base",
               "locked_smooth_linear","locked_smooth_all","locked_birth_score","locked_smoothed_union")
    if "locked_predictive" in arms:
        names=("conditional","tangent","predictive","two_paths","unadjusted","displaced_dura",
               "raw_only","dura_only","shuffled_ids","cross_term","probe_term","path_difference",
               "locked_tangent","locked_conditional","locked_predictive","locked_predictive_union",
               "locked_tangent_union","locked_mean_other")
    if "locked_angular" in arms:
        names=("conditional","tangent","predictive","angular","mean_direction","shape","normalized_cross",
               "cosine","angular_plain","angular_separate","angular_displaced","angular_sham",
               "angular_local","local_cosine","locked_tangent","locked_conditional","locked_predictive",
               "locked_angular","locked_angular_union","locked_tangent_union","locked_mean_other")
    if "locked_offset_angular" in arms:
        names=("angular","offset_angular","full_angular","rotated_angular","znorm_angular","center_angular",
               "tangent","offset_tangent","conditional","offset_conditional","locked_angular",
               "locked_tangent","locked_tangent_union","locked_offset_angular","locked_offset_angular_union")
    if "locked_rank_angular" in arms:
        names=("angular","offset_angular","rank_angular","solo_angular","first_angular","reverse_angular",
               "tangent","offset_tangent","rank_tangent","conditional","offset_conditional","rank_conditional",
               "locked_tangent","locked_tangent_union","locked_offset_angular","locked_rank_angular",
               "locked_rank_angular_union")
    if "current_pool" in arms:
        names=("conditional","tangent","pool","conditional_pool","flat","reverse","common",
               "peak","others","named","no_rank","locked_tangent","locked_tangent_union","locked_pool",
               "locked_flat","current_pool","current_flat","current_reverse")
    if "locked_tail" in arms:
        names=("pool","flat","tail","uniform","independent","easy","average","shape","guard",
               "locked_tangent","locked_tangent_union","locked_flat","locked_tail","current_tail",
               "locked_guard","locked_independent","locked_uniform")
    if "locked_monotone" in arms:
        names=("pool","flat","monotone","same_probe","ordinary","signed","equal","nonleading","top",
               "locked_monotone","locked_tangent","locked_tangent_union","locked_flat","current_monotone",
               "locked_nonleading","locked_equal","locked_same_probe")
    if "locked_clipped" in arms:
        names=("flat","all_views","nonleading","clipped","drop_second","drop_last","drop_tangent",
               "all_conditional","drop_conditional","all_common","drop_common","locked_nonleading",
               "locked_all_views","locked_tangent","locked_tangent_union","locked_flat","locked_clipped",
               "locked_drop_tangent","locked_drop_claim")
    if "locked_ramp" in arms:
        names=("ramp","steady","filter","first","second","raw_ramp","restored_ramp","direct",
               "matched","shape","inphase","quadrature","locked_ramp","locked_clipped","locked_steady",
               "locked_filter","locked_raw_ramp")
    if "locked_raw_joint" in arms:
        names=("ramp","joint","raw_joint","restored_joint","relative","point","volume","diagonal",
               "leading","trailing","stable_joint","fixed_prior","sham","joint_center",
               "locked_ramp","locked_clipped","locked_joint","locked_relative","locked_raw_joint")
    if "locked_raw_profile" in arms:
        names=("ramp","joint","profile","cross","template_cross","probe_cross","volume",
               "diagonal","cosine","quadrature","reversed_time","free_sign","separate","profile_relative",
               "locked_ramp","locked_clipped","locked_joint","locked_diagonal","locked_profile")
    a=actual[:,[arms.index(k) for k in names]]
    out["matched"].extend(quality_matches(n,y,p,day,scene,q[:,0]/scale,a,names))
    composition(n,y,days,arms,actual,p,names,out)
    rng=np.random.default_rng(144+n)
    for key,ix in (("all",np.concatenate(days,axis=1)),("first",days[0]),("second",days[1])):
        enrolled=ix[:n]
        miss=p[enrolled]!=y[enrolled]
        for topic,sel in (("miss_pairs",miss),("hit_pairs",~miss)):
            if sel.any():
                rows=[]
                condition_pairs(n,y,enrolled,sel,ix,actual,arms,pairs,rows,rng,key)
                for row in rows:
                    row["count"]=row.pop("misses")
                out[topic].extend(rows)



def registration_flow(frames,arms,y,day):
    """Paired post-score counts. Never use the last packet's decision as state."""
    out={"decision_flow":[],"permanent_switch":[],"registration_flow":[]}
    rows=np.arange(len(y))
    def count(group,**masks):
        return {name:int((group&value).sum()) for name,value in masks.items()}
    for key in ("clipped","joint","profile"):
        past=None
        old=0
        for n,(table,actual,names,p) in frames.items():
            direct=table[:,:,arms.index("tangent_link")].copy()
            if key!="clipped":
                direct+=np.tanh(.5*table[:,:,arms.index(key)])
            backup=np.tanh(.5*table[:,:,arms.index("clipped")])
            local=np.maximum(direct,backup)
            if key!="clipped":
                np.testing.assert_allclose(local,table[:,:,arms.index(key+"_link")],atol=1.e-8)
            gate=local.copy()
            if past is not None:
                assert names[:old]==previous_names
                gate[:,:old]=np.minimum(gate[:,:old],past)
            locked=table[:,:,arms.index("locked_"+key)]
            np.testing.assert_allclose(locked,gate,atol=1.e-8)
            accept=gate[rows,p]>=0
            a=direct[rows,p]>=0
            b=backup[rows,p]>=0
            local_ok=a|b
            assert np.array_equal(accept,actual[:,arms.index("locked_"+key)]>=0)
            for label,panel in [("all",y>=0)]+[(str(d),day==d) for d in np.unique(day)]:
                meta=dict(arm="locked_"+key,n=n,subset=label)
                for role,mask in (("hit",p==y),("miss",(y<n)&(y!=p)),("unknown",y>=n),
                                  ("permanent",y>=26),("old_hit",(y<old)&(p==y)),
                                  ("batch_hit",(y>=old)&(p==y))):
                    group=panel&mask
                    values=count(group,only_a=a&~b,only_b=b&~a,both=a&b,neither=~local_ok,
                                 local=local_ok,veto=local_ok&~accept,accepted=accept,
                                 accepted_a=a&~b&accept,accepted_b=b&~a&accept,accepted_both=a&b&accept)
                    assert values["local"]-values["veto"]==values["accepted"]
                    out["decision_flow"].append(dict(**meta,role=role,total=int(group.sum()),**values))
                if not old:
                    continue
                for change,mask in (("same",p==prior_p),("other_old",(p!=prior_p)&(p<old)),
                                    ("new",p>=old)):
                    pop=panel&(y>=26)&mask
                    values=count(pop,stayed=prior&accept,gained=~prior&accept,
                                 cleared=prior&~accept,still_rejected=~prior&~accept)
                    assert sum(values.values())==pop.sum()
                    if change=="same":
                        assert not values["gained"]
                    out["permanent_switch"].append(dict(**meta,old=old,switch=change,**values))
                pop=panel&(y>=old)&(y<n)
                hit=p==y
                values=count(pop,pre_reject=~prior,post_correct=hit&accept,
                             success=~prior&hit&accept,pre_fa_post_correct=prior&hit&accept,
                             pre_reject_miss=~prior&~hit,pre_reject_hit_denied=~prior&hit&~accept)
                assert values["success"]+values["pre_reject_miss"]+values["pre_reject_hit_denied"]==values["pre_reject"]
                out["registration_flow"].append(dict(**meta,old=old,total=int(pop.sum()),**values))
            old,prior,prior_p,past,previous_names=n,accept,p,gate,names
    return out


def panel_auc(y,n,s):
    """All records per device have equal weight within the selected scene or day."""
    pos,neg=y<n,y>=n
    i,a=np.unique(y[pos],return_inverse=True)
    j,b=np.unique(y[neg],return_inverse=True)
    assert len(i) and len(j)
    if PAIRED_DRAWS:
        # Count wins and ties against each negative device without allocating the full pair grid.
        x,z=s[pos],s[neg]
        counts=np.bincount(a)
        values=np.empty((len(i),len(j)))
        for k in range(len(j)):
            other=np.sort(z[b==k])
            twice=np.searchsorted(other,x)+np.searchsorted(other,x,side="right")
            values[:,k]=np.bincount(a,weights=twice)/(2.*len(other)*counts)
        return values
    cell=(a[:,None]*len(j)+b[None]).ravel()
    diff=s[pos,None]-s[None,neg]
    credit=(diff>0)+.5*(diff==0)
    return (np.bincount(cell,weights=credit.ravel())/np.bincount(cell)).reshape(len(i),len(j))


def recovery_pairs(frames,arms,ids,y,day,scene):
    """Only aggregated changes leave the independent scoring side."""
    prior,controls,prev_ids=frozen_frames(FACTORIZED)
    assert controls==arms and np.array_equal(ids,prev_ids)
    stats=registration_flow(frames,arms,y,day)
    values=stats["recovery_pairs"]=[]
    rng=np.random.default_rng(160)
    panels=[("all",y>=0)]+[(str(k),a==k) for a in (day,scene) for k in np.unique(a)]
    for n in SIZES:
        _,observed,names,p=frames[n]
        _,previous,old_names,q=prior[n]
        assert names==old_names and np.array_equal(p,q)
        for arm in ("locked_clipped","locked_joint","locked_profile","locked_tangent","locked_plane"):
            j=arms.index(arm)
            old,new=previous[:,j],observed[:,j]
            hit,miss,unknown=p==y,(p!=y)&(y<n),y>=n
            plus,minus=(old<0)&(new>=0),(old>=0)&(new<0)
            for tag,mask in panels:
                left=panel_auc(y[mask],n,old[mask])
                right=panel_auc(y[mask],n,new[mask])
                changes={}
                for k,flag in (("correct",hit),("wrong",miss),("unknown",unknown)):
                    changes[k+"_added"]=int((mask&flag&plus).sum())
                    changes[k+"_removed"]=int((mask&flag&minus).sum())
                values.append(dict(n=n,arm=arm,subset=tag,dura=float(left.mean()),pagr=float(right.mean()),
                                   **bootstrap(right-left,rng),**changes))
    return stats


def fixed_direct(y,n,linear,signal):
    """Compare within narrow direct-score differences. Count equally across observed device pairs."""
    pos,neg=y<n,y>=n
    i,a=np.unique(y[pos],return_inverse=True)
    j,b=np.unique(y[neg],return_inverse=True)
    cell=(a[:,None]*len(j)+b[None]).ravel()
    near=(abs(linear[pos,None]-linear[None,neg])<=.25).ravel()
    count=np.bincount(cell[near],minlength=len(i)*len(j))
    used=count>0
    def compare(s):
        delta=(s[pos,None]-s[None,neg]).ravel()
        credit=(delta>0)+.5*(delta==0)
        total=np.bincount(cell[near],weights=credit[near],minlength=len(count))
        return float((total[used]/count[used]).mean()) if used.any() else None
    return dict(pairs=int(near.sum()),total=len(near),devices=int(used.sum()),possible=len(count),
                direct=compare(linear),residual=compare(signal),combined=compare(linear+signal))


def insertion_pairs(frames,arms,y,day,scene,seed):
    """Jointly score two frontends, matching subjects and nominations within every contrast."""
    out=dict(admission=[],admission_auc=[])
    rng=np.random.default_rng(seed)
    width=len(arms)//2
    assert [f"dura_{k}" for k in arms[:width]]==arms[width:]
    topics=[("all",y>=0)]+[(str(k),a==k) for a in (day,scene) for k in np.unique(a)]
    for side,prefix in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            _,table,_,p=frames[n]
            conditional="birth_conditional" in arms
            main=prefix+("birth_conditional" if conditional else "birth_incumbent")
            if "birth_uniform" in arms:
                main=prefix+"birth_uniform"
            if "birth_guard" in arms:
                main=prefix+"birth_guard"
            if "birth_span_guard" in arms:
                main=prefix+"birth_span_guard"
            three="birth_mixture" in arms
            if three:
                main=prefix+"birth_mixture"
            tail="birth_student" in arms
            if tail:
                main=prefix+"birth_student"
            reference=prefix+"locked_clipped"
            baseline=table[:,arms.index(reference)]>=0
            for key in arms[:width]:
                name=prefix+key
                if key not in ("locked_clipped","locked_tangent","locked_joint","locked_profile") and not key.startswith(("birth_","always_","old_")):
                    continue
                accept=table[:,arms.index(name)]>=0
                batch=(y>=old)&(y<n)
                hit=p==y
                permanent=y>=26
                row=dict(n=n,frontend=side,arm=name,batch=int(batch.sum()),
                         batch_hits=int((batch&hit).sum()),batch_correct=int((batch&hit&accept).sum()),
                         total_correct=int((hit&accept).sum()),wrong=int(((y<n)&~hit&accept).sum()),
                         unknown=int(((y>=n)&accept).sum()),permanent=int((permanent&accept).sum()))
                if old:
                    _,prev,_,q=frames[old]
                    before=prev[:,arms.index(name)]>=0
                    change=(~before)&accept&permanent
                    row.update(pre_rejected=int((batch&~before).sum()),
                               joint=int((batch&~before&hit&accept).sum()),gained=int(change.sum()),
                               new_gained=int((change&(p>=old)).sum()),
                               old_gained=int((change&(p<old)&(p!=q)).sum()),
                               cleared=int((permanent&before&~accept).sum()))
                    assert row["gained"]==row["new_gained"]+row["old_gained"]
                out["admission"].append(row)
            comparisons=[(main,reference),(main,prefix+"birth_direct"),
                         (main,prefix+"always_incumbent"),(main,prefix+"birth_shifted")]
            stand=[(prefix+"incumbent",prefix+k) for k in
                   ("retained","shifted","all_rivals","direct","uncentered","cross_view","first_six")]
            if conditional:
                comparisons=[(main,prefix+k) for k in ("locked_clipped","birth_incumbent","birth_direct",
                             "birth_cycle_cond","birth_cos_cond","always_conditional","old_conditional")]
                stand=[(prefix+a,prefix+b) for a,b in (("joint_lr","six_lr"),("conditional","cycle_cond"),
                       ("conditional","cos_cond"),("conditional","scalar_cond"),("dot","exchangeable"),
                       ("paired_z","independent"),("paired_z","cyclic"),("incumbent","direct"),
                       ("conditional","null_cond"),("six_lr","direct"))]
            if "birth_uniform" in arms:
                comparisons=[(main,prefix+k) for k in ("locked_clipped","birth_winner","birth_direct",
                             "birth_change_mean","birth_change_cov","birth_matched","birth_native_uniform",
                             "always_uniform","old_uniform")]
                stand=[(prefix+a,prefix+b) for a,b in (
                       ("uniform","winner"),("change_mean","winner"),("change_cov","winner"),
                       ("matched","winner"),("uniform","direct"),("diag_uniform","uniform"),
                       ("diag_winner","winner"),("diag_matched","matched"),("uniform","matched"),
                       ("change_mean","change_cov"),("uniform_contrast","winner_contrast"))]
            if "birth_guard" in arms:
                comparisons=[(main,prefix+k) for k in ("birth_uniform","locked_clipped","birth_same_guard",
                             "birth_runner_guard","birth_reverse_guard","birth_residual_guard",
                             "birth_constant","birth_opposite","birth_positive")]
                stand=[(prefix+"split",prefix+k) for k in ("same","runner","reverse","residual","common","peak")]
                stand+=comparisons[1:2]
            if "birth_span_guard" in arms:
                comparisons=[(main,prefix+k) for k in ("birth_uniform","birth_guard","locked_clipped",
                             "birth_common_guard","birth_whole_guard","birth_opponent_guard",
                             "birth_diagonal_guard","birth_constant","birth_positive")]
                stand=[(prefix+"span",prefix+k) for k in
                       ("split","common","whole","diagonal","trim","level","opponent")]
                stand.extend((prefix+"common",prefix+k) for k in ("opponent","level","geometry","saturation"))
                stand+=[(prefix+"opponent",prefix+"direct"),comparisons[1]]
            if three:
                comparisons=[(main,prefix+k) for k in ("birth_uniform","locked_clipped","birth_merged",
                             "birth_hit_only","birth_miss_guard","birth_top","birth_flat","birth_linear")]
                stand=[(prefix+"mixture",prefix+k) for k in ("merged","hit_only","miss_only","linear",
                       "diagonal","top","flat","score_only","cohort_only","direct","uniform")]
                comparisons+=stand[:1]
            if tail:
                comparisons=[(main,prefix+k) for k in ("birth_mixture","birth_uniform","locked_clipped",
                             "birth_same_cov","birth_wide","birth_temperature","birth_shared",
                             "birth_flat_t","birth_flat","birth_open_background")]
                stand=[(prefix+"student",prefix+k) for k in ("mixture","same_cov","wide","temperature",
                       "shared","open_background","foreign_t","known_t","top_t","flat_t","by_count")]
                comparisons+=stand[:1]
            if not old:
                assert np.array_equal(table[:,arms.index(main)],table[:,arms.index(reference)])
            enrolled_hit=(p==y)&(y>=old)
            challenger=(y>=26)&(p>=old)
            for tag,mask in topics:
                groups=[
                    ("all",mask,comparisons if tag=="all" else comparisons[:1]),
                    ("new_hit",mask&(enrolled_hit|challenger),stand+comparisons[:1]),
                    ("new_denied",mask&(enrolled_hit|challenger)&~baseline,stand+comparisons[:1])]
                if "birth_guard" in arms or three:
                    wrong=mask&(p!=y)
                    new=wrong&(p>=old)
                    penalized=new&(table[:,arms.index(prefix+"uniform")]<0)
                    groups.extend((key,g,stand+comparisons[:1]) for key,g in
                                  (("miss",wrong),("miss_batch",new),("miss_negative",penalized)))
                for role,group,tests in groups:
                    if role!="all" and ((not old and not (three and role=="miss")) or tag.startswith("practical")):
                        continue
                    meta=dict(n=n,frontend=side,subset=tag,role=role,pos=int((group&(y<n)).sum()),
                              neg=int((group&(y>=n)).sum()))
                    if conditional and role!="all":
                        raw=table[group,arms.index(prefix+"six_lr")]
                        extra=table[group,arms.index(prefix+"conditional")]
                        out.setdefault("fixed_direct",[]).append(dict(**meta,**fixed_direct(y[group],n,raw,extra)))
                    def measure(name):
                        return panel_auc(y[group],n,table[group,arms.index(name)])
                    for arm,control in tests:
                        item=dict(**meta,arm=arm,control=control)
                        if meta["pos"] and meta["neg"]:
                            a,b=measure(arm),measure(control)
                            item.update(auc=float(a.mean()),reference=float(b.mean()),**bootstrap(a-b,rng))
                        out["admission_auc"].append(item)
            old=n
    return out


def admission_strata(frames,arms,y,keys=("birth_uniform","locked_clipped")):
    """Exact all-record AUROC contributions. Equal records per physical device."""
    out=[]
    for n in SIZES[1:]:
        old=SIZES[SIZES.index(n)-1]
        _,scores,_,p=frames[n]
        known=y<n
        denom=known.sum()*(~known).sum()
        def cohorts(v):
            return np.where(v<6,"initial",np.where(v<old,"history","batch"))
        for side,prefix in (("current",""),("historical","dura_")):
            new,base=(scores[:,arms.index(prefix+k)] for k in keys)
            def counts(key):
                delta=key[known,None]-key[None,~known]
                return (delta>0)+.5*(delta==0)
            a,b=counts(new),counts(base)
            labels=np.stack((cohorts(y[known]),cohorts(p[known]),
                             np.where(p[known]==y[known],"hit","miss")),axis=1)
            neg=cohorts(p[~known])
            for v in np.unique(labels,axis=0):
                pos=(labels==v).all(1)
                for rival in np.unique(neg):
                    idx=np.ix_(pos,neg==rival)
                    old_stat,now=b[idx],a[idx]
                    out.append(dict(n=n,frontend=side,actual=v[0],proposal=v[1],hit=v[2],unknown_proposal=rival,
                             positives=int(pos.sum()),negatives=int((neg==rival).sum()),mass=now.size/denom,
                             original=float(old_stat.mean()),current=float(now.mean()),
                             delta=float((now-old_stat).sum()/denom)))
    return {"strata":out}


def alternative_rank(frames,arms,y,day):
    """Explain frozen results only. Never use true alternative ranks in prediction."""
    rank,matched=[],[]
    for side,pre in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            table,actual,_,p=frames[n]
            missed=(y<n)&(y!=p)
            for role,mask in (("all",y>=0),("recent",p>=old),("negative",(p>=old)&
                    (actual[:,arms.index(pre+"uniform")]<0))):
                if not old and role!="all":
                    continue
                plus,minus=np.flatnonzero(mask&missed),np.flatnonzero(mask&(y>=n))
                if not len(plus) or not len(minus):
                    continue
                base=dict(n=n,frontend=side,group=role,known=len(plus),unknown=len(minus))
                for key in ("direct","uniform","tangent_link"):
                    x=table[plus,:,arms.index(pre+key)].copy()
                    r=np.arange(len(plus))
                    x[r,p[plus]]=-np.inf
                    truth=x[r,y[plus],None]
                    greater=(x>truth).sum(1)
                    same=(x==truth).sum(1)
                    rank.append(dict(**base,evidence=key,
                        top1=float((np.clip(1-greater,0,same)/same).sum()),
                        top3=float((np.clip(3-greater,0,same)/same).sum()),
                        mean_rank=float((greater+(same+1.)*.5).mean())))
                iy,a=np.unique(y[plus],return_inverse=True)
                jy,b=np.unique(y[minus],return_inverse=True)
                code=(a[:,None]*len(jy)+b[None,:]).ravel()
                shared=p[plus,None]==p[None,minus]
                for label,cond in (("same_claim",shared),("same_claim_day",shared&
                                  (day[plus,None]==day[None,minus]))):
                    selected=cond.ravel()
                    count=np.bincount(code[selected],minlength=len(iy)*len(jy))
                    valid=count>0
                    total=np.bincount(code,minlength=len(count))
                    checks=("split","runner","common","same","birth_guard","birth_uniform")
                    if "birth_span_guard" in arms:
                        checks=("split","span","whole","level","geometry","saturation",
                                "opponent","common","birth_span_guard","birth_uniform")
                    for key in checks:
                        x=actual[:,arms.index(pre+key)]
                        diff=(x[plus,None]-x[None,minus]).ravel()
                        credit=(diff>0)+.5*(diff==0)
                        score=np.bincount(code[selected],weights=credit[selected],minlength=len(count))
                        full=np.bincount(code,weights=credit,minlength=len(count))/total
                        matched.append(dict(**base,match=label,evidence=key,covered=int(valid.sum()),
                                   possible=len(count),pairs=int(selected.sum()),available=len(code),
                                   all=float(full.mean()),unmatched=float(full[valid].mean()) if valid.any() else None,
                                   restricted=float((score[valid]/count[valid]).mean()) if valid.any() else None))
            old=n
    return dict(alternative_rank=rank,matched_claim=matched)


def state_probabilities(frames,arms,y,day,keys=("mixture","right_given_known","merged")):
    """Reconstruct three-state beliefs from two frozen odds, never writing trial-level values."""
    out=[]
    for side,pre in (("current",""),("historical","dura_")):
        for n,(_,scores,_,p) in frames.items():
            def column(k):
                return scores[:,arms.index(pre+k)]
            def logprob(x):
                return -np.logaddexp(0.,-x)
            def belief(a,b):
                return np.stack((logprob(a)+logprob(b),logprob(a)+logprob(-b),logprob(-a)),axis=-1)
            L,C,merged=map(column,keys)
            logp=belief(L,C)
            post=np.exp(logp)
            assert np.allclose(post.sum(1),1.) and np.isfinite(logp).all()
            role=np.where(y>=n,2,np.where(p==y,0,1))
            target=np.eye(3)[role]
            known=(y<n).astype(float)
            losses={"brier":(np.exp(logprob(L))-known)**2,
                    "merged_brier":(np.exp(logprob(merged))-known)**2,
                    "logloss":np.logaddexp(0.,L)-known*L,
                    "merged_logloss":np.logaddexp(0.,merged)-known*merged,
                    "three_brier":np.square(target-post).sum(1),
                    "three_logloss":-logp[np.arange(len(y)),role]}
            for tag,mask in [("all",np.ones(len(y),bool))]+[(str(v),day==v) for v in np.unique(day)]:
                base=np.zeros(len(y))
                for t in (y<n,y>=n):
                    ids,inv,num=np.unique(y[mask&t],return_inverse=True,return_counts=True)
                    base[mask&t]=.5/len(ids)/num[inv]
                for label,group in (("balanced",mask),("known",mask&(y<n)),("hit",mask&(role==0)),
                                    ("wrong",mask&(role==1)),("foreign",mask&(role==2))):
                    w=base*group
                    w=w/w.sum()
                    bad=np.where(y<n,np.exp(logprob(-L)),np.exp(logprob(L)))>=.9
                    out.append(dict(frontend=side,n=n,subset=tag,role=label,count=int(group.sum()),
                                    hit=float(w@post[:,0]),wrong=float(w@post[:,1]),unknown=float(w@post[:,2]),
                                    known=float(w@(1.-post[:,2])),correct_given_known=float(w@np.exp(logprob(C))),
                                    high_conf_errors=int((bad&group).sum()),
                                    **{k:float(w@v) for k,v in losses.items()}))
    return out


def tail_audit(frames,arms,y,day):
    """Balanced proper scores and paired TX intervals, separate from fused decisions."""
    rng=np.random.default_rng(167)
    rows,pairs=[],[]
    modes=("mixture","student","same_cov","wide","temperature","shared","open_background",
           "by_count","known_t","foreign_t","top_t","top","flat_t","flat")
    contrasts=[("student",k) for k in modes if k!="student"]
    contrasts.extend((k,"mixture") for k in ("wide","temperature","same_cov","shared","by_count"))
    for n,(_,table,_,p) in frames.items():
        for tag,mask in [("all",y>=0)]+[(str(k),day==k) for k in np.unique(day)]:
            ids,inv,num=np.unique(y[mask],return_inverse=True,return_counts=True)
            known=y[mask]<n
            weights=np.zeros((5000,len(ids)))
            base=np.zeros(len(ids))
            for group in (ids<n,ids>=n):
                size=int(group.sum())
                base[group]=.5/size
                weights[:,group]=rng.multinomial(size,np.full(size,1./size),len(weights))*(.5/size)
            for side,pre in (("current",""),("historical","dura_")):
                meta=dict(n=n,frontend=side,subset=tag)
                def col(k):
                    return table[mask,arms.index(pre+k)]
                g=col("mixture")
                assert np.allclose(g*.5,col("temperature"),atol=1e-10)
                high=lambda s:np.where(known,-s,s)>=np.log(9.)
                bad=high(g)
                old=col("birth_mixture")>=0
                risk={}
                for key in modes:
                    s=col(key)
                    prob=np.exp(-np.logaddexp(0.,-s))
                    errors=high(s)
                    accept=col("birth_"+key)>=0
                    loss=((prob-known)**2,np.logaddexp(0.,np.where(known,-s,s)))
                    risk[key]=np.stack([np.bincount(inv,weights=a)/num for a in loss],axis=1)
                    brier,nll=base@risk[key]
                    row=dict(**meta,model=key,brier=float(brier),logloss=float(nll),
                             high=int(errors.sum()),sign_changes=int(((g>=0)!=(s>=0)).sum()))
                    for label,role,wrong in (("foreign",~known,accept),("known",known,~accept)):
                        for statistic,event in (("high",errors),("removed",bad&~errors),
                                                ("added",~bad&errors),("passed_error",errors&wrong)):
                            row[label+"_"+statistic]=int((role&event).sum())
                    row.update(foreign_rescued=int((bad&~known&old&~accept).sum()),
                               foreign_new=int((bad&~known&~old&accept).sum()),
                               correct_gained=int(((p[mask]==y[mask])&~old&accept).sum()),
                               correct_lost=int(((p[mask]==y[mask])&old&~accept).sum()),
                               fa_gained=int((~known&~old&accept).sum()),fa_cleared=int((~known&old&~accept).sum()))
                    rows.append(row)
                for model,control in contrasts:
                    diff=risk[model]-risk[control]
                    row=dict(**meta,model=model,control=control)
                    for key,value,(lo,hi) in zip(("brier","logloss"),base@diff,
                                                np.quantile(weights@diff,[.025,.975],axis=0).T):
                        row.update({key:float(value),key+"_lo":float(lo),key+"_hi":float(hi)})
                    pairs.append(row)
    return dict(tail_calibration=rows,tail_contrasts=pairs)


def gate_interval(frames,arms,n,pre,policy):
    """Envelope of the fixed R88 name across earlier banks, at the deployed zero cut."""
    p=frames[n][3]
    lo=np.full(len(p),np.inf)
    hi=lo.copy()
    open_lo=lo.copy()
    open_hi=lo.copy()
    reconstructed={k:lo.copy() for k in ("mixture","student")}
    birth=np.zeros(len(p),int)
    previous=0
    for size in SIZES:
        if size>n:
            break
        table=frames[size][0]
        live=np.flatnonzero(p<size)
        j=p[live]
        born=j>=previous
        birth[live[born]]=size
        def pick(key):
            return table[live,j,arms.index(pre+key)]
        claim=pick("tangent_link")
        member=np.tanh(.5*pick("clipped"))
        active={"birth":born&(previous>0),"always":np.ones_like(born),"old":~born}[policy]
        def reduce(values,offset):
            local=np.maximum(claim+np.where(active,offset,0.),member)
            values[live]=np.minimum(values[live],local)
        reduce(lo,-1.)
        reduce(hi,1.)
        reduce(open_lo,-np.inf)
        reduce(open_hi,np.inf)
        for key,values in reconstructed.items():
            reduce(values,np.tanh(.5*pick(key)))
        previous=size
    actual=frames[n][1]
    for key,values in reconstructed.items():
        np.testing.assert_allclose(values,actual[:,arms.index(pre+policy+"_"+key)],atol=1.e-12,rtol=1.e-12)
    assert (birth>0).all() and (open_lo<=lo).all() and (hi<=open_hi).all()
    columns=[i for i,key in enumerate(arms) if key.startswith(pre+policy+"_")]
    assert len(columns)>0
    assert ((actual[:,columns]>=lo[:,None]-1.e-12)&(actual[:,columns]<=hi[:,None]+1.e-12)).all()
    return lo,hi,open_lo,open_hi,birth


def gate_limits(frames,arms,y,day,scene):
    """Truth-side impossibility bounds only. No packet scores are exported."""
    limits,paths=[],[]
    topics=[("all",y>=0)]+[(str(v),a==v) for a in (day,scene) for v in np.unique(a)]
    for side,pre in (("current",""),("historical","dura_")):
        for policy in ("birth","always","old"):
            previous=0
            for n in SIZES:
                _,score,_,p=frames[n]
                lo,hi,open_lo,open_hi,birth=gate_interval(frames,arms,n,pre,policy)
                known=y<n
                hit=p==y
                meta=dict(frontend=side,policy=policy,n=n)
                for tag,mask in topics:
                    def macro(role,event):
                        ids,ix,count=np.unique(y[role&mask],return_inverse=True,return_counts=True)
                        return float((np.bincount(ix,weights=event[role&mask])/count).mean())
                    def bound(a,b):
                        return (macro(known,b>=0),macro(~known,a<0),macro(known,hit&(b<0)))
                    c,r,loss=bound(lo,hi)
                    uc,ur,ul=bound(open_lo,open_hi)
                    # The favorable ordering counts a pair only if its endpoints can attain it.
                    area=panel_auc(y[mask],n,np.where(known,hi,lo)[mask])
                    rec=dict(**meta,subset=tag,C_max=c,R_max=r,loss_min=loss,
                             auc_max=float(area.mean()),unbounded_C_max=uc,
                             unbounded_R_max=ur,unbounded_loss_min=ul,
                             forced_FA=int(((lo>=0)&~known&mask).sum()),
                             forced_FR=int(((hi<0)&known&mask).sum()),
                             forced_correct_loss=int(((hi<0)&hit&mask).sum()))
                    if previous:
                        batch=(y>=previous)&known&mask
                        rec.update(batch=int(batch.sum()),joint_max=int((batch&hit&(before<0)&(hi>=0)).sum()))
                    limits.append(rec)
                if policy=="birth":
                    high=score[:,arms.index(pre+"mixture")]>=np.log(9.)
                    passed=score[:,arms.index(pre+"birth_mixture")]>=0
                    student=score[:,arms.index(pre+"birth_student")]>=0
                    fixed=birth==SIZES[0]
                    for group,select in (("all",~known),("high",~known&high),
                                         ("correct",hit),("wrong",known&~hit)):
                        for size in (0,*[s for s in SIZES if s<=n]):
                            use=select&passed&((birth==size) if size else True)
                            events=(fixed,~fixed&(open_lo>=0),~fixed&(open_lo<0)&(lo>=0),lo<0)
                            row=dict(**meta,group=group,first=size,accepted=int(use.sum()),
                                     still_accepted=int((use&student).sum()))
                            cols=("initial","member_bypass","strong_claim","movable")
                            row.update({k:int((use&v).sum()) for k,v in zip(cols,events)})
                            assert sum(row[k] for k in cols)==row["accepted"]
                            paths.append(row)
                previous=n
                before=lo
    return dict(gate_bounds=limits,gate_routes=paths)


def renewal_diagnostics(frames,arms,y,day,scene,*,main="renew_pooled",seed=168,extra=()):
    """Evaluate changed nominations separately from boundary drift on the same name."""
    halves=len(arms)//2
    assert arms[halves:]==["dura_"+k for k in arms[:halves]]
    rng=np.random.default_rng(seed)
    report=dict(admission=[],admission_auc=[],renewal_changes=[],renewal_paths=[])
    topics=[("all",y>=0)]+[(str(v),a==v) for a in (day,scene) for v in np.unique(a)]
    controls=("locked_clipped","birth_uniform","floor_pooled","live_pooled","renew_legacy",
              "renew_max_paths","renew_no_kernel","renew_no_rest","renew_with_self","renew_nominee",
              "renew_alternative","renew_equal","renew_exchangeable","renew_bounded","renew_no_front")
    if extra:
        controls=controls[:2]+extra
    for side,pre in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            _,s,_,p=frames[n]
            known=y<n
            permanent=y>=26
            hit=y==p
            batch=known&(y>=old)
            meta=dict(n=n,frontend=side)
            def col(key):
                return s[:,arms.index(pre+key)]
            np.testing.assert_allclose(col("floor_legacy"),col("locked_clipped"),atol=1.e-12)
            if old:
                _,prev,_,q=frames[old]
                same=p==q
                changed_old=(p<old)&~same
                changed_new=p>=old
            for key in arms[:halves]:
                name=pre+key
                a=col(key)>=0.
                count=lambda t:int(t.sum())
                row=dict(**meta,arm=name,batch=count(batch),batch_hits=count(batch&hit),
                         batch_correct=count(batch&hit&a),total_correct=count(hit&a),
                         wrong=count(known&~hit&a),unknown=count(~known&a),permanent=count(permanent&a))
                if old:
                    b=prev[:,arms.index(name)]>=0.
                    gain=permanent&~b&a
                    loss=permanent&b&~a
                    row.update(pre_rejected=count(batch&~b),joint=count(batch&~b&hit&a),
                               gained=count(gain),cleared=count(loss))
                    for tag,event in (("same",same),("old",changed_old),("new",changed_new)):
                        row[tag+"_gained"]=count(gain&event)
                        row[tag+"_cleared"]=count(loss&event)
                    assert row["gained"]==sum(row[k+"_gained"] for k in ("same","old","new"))
                report["admission"].append(row)
            for key in controls:
                a,b=col(main)>=0,col(key)>=0
                for label,region in (("all",y>=0),("original",y<6),("history",(y>=6)&(y<old)),
                                     ("batch",batch),("permanent",permanent)):
                    row=dict(**meta,arm=pre+main,control=pre+key,role=label)
                    for k,mask in (("correct",hit),("wrong",known&~hit),("foreign",~known)):
                        mark=mask&region
                        row[k+"_gained"]=count(mark&a&~b)
                        row[k+"_lost"]=count(mark&~a&b)
                    report["renewal_changes"].append(row)
            for tag,mask in topics:
                for role,region in (("all",mask),("hit",mask&(hit|~known)),("miss",mask&~hit)):
                    if role!="all" and tag!="all":
                        continue
                    def measure(k):
                        return panel_auc(y[region],n,col(k)[region])
                    estimate=measure(main)
                    for key in controls if tag=="all" else controls[:2]:
                        ref=measure(key)
                        report["admission_auc"].append(dict(**meta,subset=tag,role=role,arm=pre+main,
                            control=pre+key,auc=float(estimate.mean()),reference=float(ref.mean()),
                            **bootstrap(estimate-ref,rng)))
            x=col("live_nominee")
            w=col("live_alternative")
            other=2.*w-col("clipped")
            for role,mask in (("hit",hit),("wrong",known&~hit),("foreign",~known)):
                row=dict(**meta,role=role,count=count(mask))
                for label,t in (("D",x),("W",w),("L",col("identity_lr")),("T",other),
                                ("candidate",col("tangent_link")),("member",col("clipped")),
                                ("live",col("live_pooled")),("renew",col("renew_pooled"))):
                    row[label+"_median"]=float(np.median(t[mask]))
                    row[label+"_positive"]=count(mask&(t>=0))
                row["alternative_larger"]=count(mask&(w>x))
                row["member_overturned"]=count(mask&(col("clipped")>=0)&(w<0))
                row["alone_admitted"]=count(mask&(x<0)&(col("live_pooled")>=0))
                report["renewal_paths"].append(row)
            old=n
    report.update(admission_strata(frames,arms,y,(main,"locked_clipped")))
    return report


def coupled_diagnostics(frames,arms,y,day,scene):
    extras=("floor_matched","renew_matched","live_matched","relax_matched",
            "select_unchanged","select_marginal","select_random","select_unscaled",
            "select_peak","select_average","renew_pooled","delta_matched")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="select_matched",seed=169,extra=extras)
    routes=[]
    for side,pre in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            _,s,_,p=frames[n]
            def col(key):
                return s[:,arms.index(pre+key)]
            d=col("delta_matched")
            member=col("clipped")
            e=col("new_enrichment")
            local=col("live_matched")>=0
            c=col("tangent_link")
            np.testing.assert_allclose(np.maximum(c,np.tanh(.5*(member+d))),col("live_matched"))
            np.testing.assert_allclose(col("floor_unchanged"),col("locked_clipped"))
            for key in ("matched","unchanged","random","marginal","peak","average","unscaled"):
                seq=[col(k+"_"+key) for k in ("floor","select","relax","live")]
                assert all((a<=b).all() for a,b in zip(seq,seq[1:]))
            eligible=p<old
            denied=np.zeros(len(p),bool)
            if old:
                table=frames[old][0]
                ix=np.flatnonzero(eligible)
                denied[ix]=table[ix,p[ix],arms.index(pre+"select_matched")]<0
            test=denied&local
            gate=test&(member>=0)&(d>=0)
            actual=col("select_matched")>=0
            assert np.array_equal(actual,(local&~denied)|(gate&(e>=0)))
            for role,mask in (("hit",p==y),("wrong",(p!=y)&(y<n)),("foreign",y>=n)):
                count=lambda event:int((event&mask).sum())
                routes.append(dict(frontend=side,n=n,role=role,count=int(mask.sum()),
                    original=count(member>=0),member=count(member+d>=0),
                    lost=count((member>=0)&(member+d<0)),gained=count((member<0)&(member+d>=0)),
                    previous_W=count(col("live_alternative")>=0),delta=float(np.median(d[mask])),
                    alone=count(local&(c<0)),prior_denied=count(denied),live_now=count(test),
                    nonnegative_member=count(test&(member>=0)),nonnegative_delta=count(gate),
                    reopened=count(gate&(e>=0)),above_floor=count(actual&(col("floor_matched")<0)),
                    loose_only=count(~actual&(col("relax_matched")>=0))))
            old=n
    data["coupled_routes"]=routes
    return data


def conditional_reversal(frames,arms,ids,y,day,scene):
    """Matched discrimination and role of the true name, exclusively after frozen R169 scoring."""
    summary,roles=[],[]
    for side,pre,source in (("current","",PAGR),("historical","dura_",ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r127")):
        for n in SIZES:
            table,s,names,p=frames[n]
            ix=np.arange(len(y))
            with np.load(source/f"osr/choices-{n}.npz",allow_pickle=False) as raw:
                assert np.array_equal(raw["ids"],ids) and raw["names"].tolist()==names
                fields=raw["predictive"][:,:6]
            winners=fields==fields.max(-1,keepdims=True)
            support=winners/winners.sum(-1,keepdims=True)
            votes=support[ix,:,p].sum(1)
            def col(k):
                return s[:,arms.index(pre+k)]
            own=table[:,:,arms.index(pre+"identity_lr")].copy()
            own[ix,p]=-np.inf
            total=np.logaddexp.reduce(own,axis=1)
            t=total-np.log(n-1.)
            np.testing.assert_allclose(t,2.*col("live_alternative")-col("clipped"),atol=1.e-10)
            meta=dict(n=n,frontend=side)
            wrong=(y<n)&(p!=y)
            unknown=y>=n
            left,right=np.flatnonzero(wrong),np.flatnonzero(unknown)
            # Replacing the true name's unnormalised weight by the mean of other
            # non-nominated names gives the exact same-denominator displacement.
            true=own[left,y[left]]
            share=np.exp(true-total[left])
            rest=own[left].copy()
            rest[np.arange(len(left)),y[left]]=-np.inf
            replacement=np.logaddexp.reduce(rest,axis=1)-np.log(n-2.)
            change=t[left]-replacement
            for group,region in (("hit",p==y),("wrong",wrong),("foreign",unknown)):
                info=dict(**meta,group=group,count=int(region.sum()),zero=int((votes[region]==0).sum()),
                          mean_votes=float(votes[region].mean()),mean_other=float(t[region].mean()),
                          mean_claim=float(col("identity_lr")[region].mean()))
                if group=="wrong":
                    info.update(mean_share=float(share.mean()),median_share=float(np.median(share)),
                                uniform_share=1./(n-1),stronger=int((change>0).sum()),
                                effect=float(change.mean()),median_effect=float(np.median(change)),
                                background=float(replacement.mean()))
                roles.append(info)
            def same(a):
                return a[left,None]==a[None,right]
            group=same(day)&same(p)
            both=group&same(votes)
            groups=(("all",same(p)|~same(p)),("day",same(day)),("day_scene",same(day)&same(scene)),
                    ("nominee",same(p)),("day_nominee",group),("votes",same(votes)),
                    ("day_nominee_votes",both),("day_scene_nominee_votes",both&same(scene)))
            scores={"T":t,"direct":col("identity_lr"),"delta":col("delta_matched"),
                    "member":col("clipped"),"baseline":col("locked_clipped"),"selected":col("select_matched")}
            cells=y[left,None]*36+y[None,right]
            for label,test in groups:
                count=int(test.sum())
                record=dict(**meta,match=label,pairs=count,possible=int(test.size),
                            known_covered=int(test.any(1).sum()),unknown_covered=int(test.any(0).sum()),
                            tx_pairs=int(len(np.unique(cells[test]))))
                if count:
                    _,group_id,num=np.unique(cells[test],return_inverse=True,return_counts=True)
                    for key,v in scores.items():
                        diff=(v[left,None]-v[None,right])[test]
                        credit=(diff>0)+.5*(diff==0)
                        record[key+"_pair"]=float(credit.mean())
                        record[key+"_device"]=float((np.bincount(group_id,weights=credit)/num).mean())
                summary.append(record)
    return dict(conditional_matches=summary,identity_share=roles)


def projected_diagnostics(frames,arms,y,day,scene):
    extras=("floor_radial","live_radial","identity_radial","other_radial","unpenalized_radial",
            "either_plain","either_absolute","either_centered","either_fixed_radius","either_reverse")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="either_radial",seed=170,extra=extras)
    paths,contrasts=[],[]
    rng=np.random.default_rng(170)
    for side,pre in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            _,s,_,p=frames[n]
            meta=dict(frontend=side,n=n)
            def col(key):
                return s[:,arms.index(pre+key)]
            np.testing.assert_allclose(col("floor_plain"),col("locked_clipped"),atol=1.e-11)
            for key in ("radial","centered","fixed_radius","absolute","reverse","plain"):
                for route in ("identity","other"):
                    seq=[col(k+"_"+key) for k in ("floor",route,"either","live")]
                    assert all((a<=b).all() for a,b in zip(seq,seq[1:]))
            c,r=col("tangent_link"),col("clipped")
            w=col("rest_radial")
            m=col("live_radial")>=0
            assert np.array_equal(m,(c>=0)|(r+w>=0))
            denied=np.zeros(len(p),bool)
            if old:
                ix=np.flatnonzero(p<old)
                denied[ix]=frames[old][0][ix,p[ix],arms.index(pre+"either_radial")]<0
            hit=p==y
            eligible=denied&m
            identity=eligible&(c>=0)&(col("gallery_claim")>=np.log(n))
            member=eligible&(r>=0)&(col("gallery_new")>=0)
            reopen=identity|member
            accept=col("either_radial")>=0
            assert np.array_equal(accept,(m&~denied)|reopen)
            for role,mask in (("hit",hit),("wrong",(y<n)&~hit),("foreign",y>=n)):
                count=lambda e:int((e&mask).sum())
                row=dict(**meta,role=role,count=int(mask.sum()),prior_denied=count(denied),
                         eligible=count(eligible),positive_claim=count(eligible&(c>=0)),
                         identity=count(identity),other=count(member),both=count(identity&member),
                         reopened=count(reopen),above_floor=count(accept&(col("floor_radial")<0)),
                         member_gain=count((c<0)&(r<0)&m),member_loss=count((c<0)&(r>=0)&~m),
                         raw_member=count(r>=0),augmented_member=count(r+w>=0))
                for key in ("rest_absolute","rest_centered","rest_radial","rest_fixed_radius","gallery_claim"):
                    row[key]=float(np.median(col(key)[mask]))
                paths.append(row)
            for role,group,target,controls in (
                    ("miss",~hit,"rest_radial",("rest_absolute","rest_centered","rest_fixed_radius",
                                            "rest_reverse","clipped")),
                    ("hit",hit|(y>=n),"gallery_claim",("identity_lr","tangent_link"))):
                for tag,subset in [("all",y>=0)]+[(str(k),day==k) for k in np.unique(day)]:
                    region=group&subset
                    if not (region&(y<n)).any() or not (region&(y>=n)).any():
                        continue
                    def measure(k):
                        return panel_auc(y[region],n,col(k)[region])
                    a=measure(target)
                    for key in controls:
                        ref=measure(key)
                        contrasts.append(dict(**meta,subset=tag,role=role,arm=target,control=key,
                            auc=float(a.mean()),reference=float(ref.mean()),**bootstrap(a-ref,rng)))
            old=n
    data.update(projected_routes=paths,projected_auc=contrasts)
    return data


def scale_diagnostics(frames,arms,y,day,scene):
    extras=("live_add_conjugate","floor_add_conjugate","review_gate_conjugate",
            "review_common_conjugate","review_difference_conjugate","review_add_radial",
            "review_add_absolute","review_add_flat","review_add_scale","review_add_center",
            "review_add_location","review_add_plugin")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="review_add_conjugate",seed=171,extra=extras)
    paths,contrasts=[],[]
    rng=np.random.default_rng(171)
    for side,pre in (("current",""),("historical","dura_")):
        old=0
        for n in SIZES:
            table,s,_,p=frames[n]
            meta=dict(frontend=side,n=n)
            def col(key):
                return s[:,arms.index(pre+key)]
            np.testing.assert_allclose(col("floor_gate_conjugate"),col("locked_clipped"),atol=1.e-11)
            np.testing.assert_array_equal(col("h_absolute"),col("identity_lr"))
            c,r=col("tangent_link"),col("clipped")
            h,L=col("h_conjugate"),col("identity_lr")
            for link in ("add","difference","gate","common"):
                key=link+"_conjugate"
                now=col("live_"+key)
                score=col("review_"+key)
                assert ((col("floor_"+key)<=score)&(score<=now)).all()
                denied=np.zeros(len(p),bool)
                if old:
                    ix=np.flatnonzero(p<old)
                    denied[ix]=frames[old][0][ix,p[ix],arms.index(pre+"review_"+key)]<0
                active=now>=0
                test=active&denied
                reopen=test&(c>=0)&(h>=np.log(n))
                assert np.array_equal(score>=0,(active&~denied)|reopen)
                base=col("locked_clipped")>=0
                for label,mask in (("hit",p==y),("wrong",(p!=y)&(y<n)),("foreign",y>=n)):
                    count=lambda v:int((mask&v).sum())
                    paths.append(dict(**meta,role=label,link=link,count=int(mask.sum()),current=count(active),
                        prior_denied=count(denied),eligible=count(test),reopened=count(reopen),accepted=count(score>=0),
                        gained=count(~base&(score>=0)),lost=count(base&(score<0)),
                        raw_positive=count(L>=np.log(n)),prior_positive=count(h>=np.log(n)),
                        correction=float(np.median((h-L)[mask])),absolute=float(np.median(L[mask])),
                        centered=float(np.median(col("h_center")[mask])),
                        conjugate=float(np.median(h[mask])),radial=float(np.median(col("h_radial")[mask]))))
            for tag,subset in [("all",y>=0)]+[(str(k),day==k) for k in np.unique(day)]:
                for role,group in (("hit",(p==y)|(y>=n)),("miss",p!=y),("all",y>=0)):
                    region=subset&group
                    if not (region&(y<n)).any() or not (region&(y>=n)).any():
                        continue
                    def measure(k):
                        return panel_auc(y[region],n,col(k)[region])
                    checks=[("review_difference_conjugate","locked_clipped"),
                            ("review_difference_conjugate","review_difference_location"),
                            ("review_difference_conjugate","review_add_conjugate")]
                    if role!="all":
                        checks+=[("h_conjugate","h_"+k) for k in
                                 ("absolute","center","radial","scale","flat","plugin","location")]
                        checks+=[("h_radial","h_center"),("h_center","h_absolute")]
                    for arm,key in checks:
                        a,ref=measure(arm),measure(key)
                        contrasts.append(dict(**meta,subset=tag,role=role,arm=arm,control=key,
                            auc=float(a.mean()),reference=float(ref.mean()),**bootstrap(a-ref,rng)))
            old=n
    data.update(scale_routes=paths,scale_auc=contrasts)
    return data


def fractional_bound(edges,hit,*,method="highs"):
    """Dual certificate only. Round DOWN the edge weights, verify capacities as integers."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    known,foreign=edges.shape
    i,j=np.nonzero(edges)
    all_cap,hit_cap=known//10,known//50
    if not len(i):
        return dict(weight=0,common=0,extra=0,denom=1,dual_min_fa=0)
    k=np.arange(len(i))
    a,b=np.arange(known),np.flatnonzero(hit)
    rows=np.r_[i,known+j,a,b]
    cols=np.r_[k,k,np.full(len(a),len(i)),np.full(len(b),len(i)+1)]
    mat=coo_matrix((np.r_[np.ones(2*len(i)),-np.ones(len(a)+len(b))],(rows,cols)),
                   shape=(known+foreign,len(i)+2)).tocsr()
    # Each unit entering a rejected unknown must come from a rejected known.
    opt=linprog(np.r_[-np.ones(len(i)),all_cap,hit_cap],A_ub=mat,
                b_ub=np.r_[np.zeros(known),np.ones(foreign)],bounds=(0,None),method=method)
    if not opt.success:
        raise RuntimeError(opt.message)
    weights=np.floor(np.maximum(0.,opt.x[:-2])*1.e6).astype(np.int64)
    outgoing=np.zeros(known,dtype=np.int64)
    incoming=np.zeros(foreign,dtype=np.int64)
    np.add.at(outgoing,i,weights)
    np.add.at(incoming,j,weights)
    common=int(outgoing[~hit].max(initial=0))
    extra=max(0,int(outgoing[hit].max(initial=0))-common)
    denom=max(1,int(incoming.max()))
    mass=int(weights.sum())
    balance=mass-common*all_cap-extra*hit_cap
    lower=max(0,(balance+denom-1)//denom)
    assert (outgoing<=common+hit*extra).all() and (incoming<=denom).all() and lower<=foreign
    return dict(weight=mass,common=common,extra=extra,denom=denom,dual_min_fa=lower)


def scale_limits(frames,arms,y):
    """Post-score impossibility tests for monotone fusion, including historical gate inputs."""
    out=[]
    assert np.array_equal(np.bincount(y),np.full(36,48))
    for side,pre in (("current",""),("historical","dura_")):
        for n in SIZES:
            _,current,_,p=frames[n]
            known=y<n
            hit=p[known]==y[known]
            same=p[known,None]==p[~known][None,:]
            groups={"original":("c","r"),"primary":("c","r","conjugate"),
                    "difference":("c","r","conjugate","change"),
                    "combined":("c","r","conjugate","change","absolute","radial"),
                    "all_scores":("c","r","change","absolute","radial","conjugate","center","location",
                                  "flat","scale","plugin"),
                    "all_changes":("c","r","absolute","radial","conjugate","center","location","flat","scale","plugin",
                                   "change","diff_radial","diff_center","diff_location","diff_flat","diff_scale","diff_plugin")}
            graphs={g:same.copy() for g in groups}
            for size in SIZES:
                if size>n:
                    break
                rows=np.flatnonzero(p<size)
                table=frames[size][0][rows,p[rows]]
                values={k:table[:,arms.index(pre+"h_"+k)] for k in
                        ("absolute","radial","conjugate","center","location","flat","scale","plugin")}
                values.update({"diff_"+k:values[k]-values["absolute"] for k in
                               ("radial","center","location","flat","scale","plugin")})
                values.update(c=table[:,arms.index(pre+"tangent_link")],r=table[:,arms.index(pre+"clipped")],
                              change=values["conjugate"]-values["absolute"])
                for key,v in values.items():
                    scores=np.zeros(len(p))
                    scores[rows]=v
                    ordered=scores[known,None]<=scores[~known][None,:]
                    for g,keys in groups.items():
                        if key in keys:
                            graphs[g]&=ordered
            for group,graph in graphs.items():
                classic=necessary_errors(graph,hit)
                cert=fractional_bound(graph,hit)
                minimum=max(classic["min_fa"],cert["dual_min_fa"])
                rules=["locked_clipped"]
                if group!="original":
                    rules.extend(["review_add_conjugate","review_common_conjugate","review_gate_conjugate"])
                if group not in ("original","primary"):
                    rules.append("review_difference_conjugate")
                if group=="all_changes":
                    rules.extend([name for name in arms if name.startswith(("review_","floor_add_","live_add_"))])
                left,right=np.nonzero(graph)
                for rule in rules:
                    yes=current[:,arms.index(pre+rule)]>=0
                    assert not (yes[known][left]&~yes[~known][right]).any()
                out.append(dict(frontend=side,n=n,group=group,coordinates="+".join(groups[group]),
                          **classic,**cert,certified_FA=minimum,certified_R_max=1.-minimum/int((~known).sum())))
    return dict(scale_limits=out)


def view_contrasts(frames,arms,y,day,scene,ids):
    extras=("floor_direct_conditional","live_direct_conditional","review_direct_none",
            "review_difference_none","review_difference_conditional","review_joint_conditional",
            "review_direct_residual","review_direct_dependent","review_direct_diagonal",
            "review_direct_top","review_direct_selected","review_direct_scalar")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="review_direct_conditional",seed=172,extra=extras)
    pairs,matched,roles=[],[],[]
    rng=np.random.default_rng(172)
    for side,pre,source in (("current","",PAGR),("historical","dura_",ROOT/"20261229-phase2-osr-aligned-wisig-s2026092701-r127")):
        old=0
        for n in SIZES:
            _,s,names,p=frames[n]
            meta=dict(frontend=side,n=n)
            def col(key):
                return s[:,arms.index(pre+key)]
            with np.load(source/f"osr/choices-{n}.npz",allow_pickle=False) as source_file:
                assert np.array_equal(source_file["ids"],ids) and source_file["names"].tolist()==names
                z=source_file["predictive"][:,:6]
            win=z==z.max(-1,keepdims=True)
            vote=(win/win.sum(-1,keepdims=True))[np.arange(len(y)),:,p].sum(1)
            L=col("identity_lr")
            d=col("view_conditional")
            np.testing.assert_allclose(col("enhanced_lr"),L+d)
            np.testing.assert_allclose(d,col("view_residual")+col("view_dependent"),atol=1.e-9)
            np.testing.assert_allclose(col("floor_direct_none"),col("locked_clipped"))
            foreign=y>=n
            hit=p==y
            eligible=np.zeros(len(y),bool)
            if old:
                ix=np.flatnonzero(p<old)
                eligible[ix]=frames[old][0][ix,p[ix],arms.index(pre+"review_direct_conditional")]<0
            active=col("live_direct_conditional")>=0
            reopened=eligible&active&(col("tangent_link")>=0)&(col("h_conjugate")+d>=np.log(n))
            assert np.array_equal(col("review_direct_conditional")>=0,active&(~eligible|reopened))
            for label,region in (("hit",hit),("wrong",~hit&~foreign),("foreign",foreign)):
                def count(event):
                    return int((event&region).sum())
                roles.append(dict(**meta,role=label,count=int(region.sum()),
                    mean_votes=float(vote[region].mean()),zero_votes=count(vote==0),
                    median_delta=float(np.median(d[region])),median_L=float(np.median(L[region])),
                    positive=count(d>=0),reopened=count(reopened),eligible=count(eligible&active)))
            for role,known in (("hit",hit),("miss",~hit&~foreign)):
                i,j=np.flatnonzero(known),np.flatnonzero(foreign)
                def same(x):
                    return x[i,None]==x[None,j]
                narrow=np.abs(L[i,None]-L[None,j])<=.1
                same_day=same(day)&same(p)
                cells=y[i,None]*36+y[j]
                for label,mask in (("day_name",same_day),("close",narrow),("day_name_close",same_day&narrow),
                                   ("day_name_close_votes",same_day&narrow&same(vote))):
                    row=dict(**meta,role=role,match=label,possible=int(mask.size),pairs=int(mask.sum()),
                             positive_covered=int(mask.any(1).sum()),negative_covered=int(mask.any(0).sum()))
                    if mask.any():
                        _,inv,counts=np.unique(cells[mask],return_inverse=True,return_counts=True)
                        row["tx_pairs"]=int(len(counts))
                        for k in ("identity_lr","enhanced_lr","view_conditional","view_residual","view_dependent","view_diagonal"):
                            a=col(k)
                            diff=(a[i,None]-a[None,j])[mask]
                            row[k]=float((np.bincount(inv,weights=(diff>0)+.5*(diff==0))/counts).mean())
                    matched.append(row)
                for tag,subset in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
                    region=subset&(known|foreign)
                    if not (region&known).any():
                        continue
                    def measure(key):
                        return panel_auc(y[region],n,col(key)[region])
                    checks=[("enhanced_lr","identity_lr"),("view_conditional","view_residual"),
                            ("view_conditional","view_diagonal"),("review_direct_conditional","review_direct_none")]
                    if tag=="all":
                        checks.extend(("view_conditional","view_"+k) for k in ("dependent","scalar","top","selected"))
                    for key,ref in checks:
                        a,b=measure(key),measure(ref)
                        pairs.append(dict(**meta,role=role,subset=tag,arm=key,control=ref,
                             auc=float(a.mean()),reference=float(b.mean()),**bootstrap(a-b,rng)))
            old=n
    data.update(view_auc=pairs,view_match=matched,view_roles=roles)
    return data


def additional_bounds(frames,arms,y,*,prior=None):
    """Same nominee, all existing versions. Audit incremental coordinates against existing orders."""
    assert np.array_equal(np.bincount(y),np.full(36,48))
    result=[]
    for side,pre in (("current",""),("historical","dura_")):
        for n in SIZES:
            _,s,_,p=frames[n]
            known=y<n
            hit=p[known]==y[known]
            primary=p[known,None]==p[~known][None,:]
            diff,view,other=primary.copy(),primary.copy(),primary.copy()
            for size in SIZES:
                if size>n:
                    break
                ix=np.flatnonzero(p<size)
                t=frames[size][0][ix,p[ix]]
                def column(k):
                    return t[:,arms.index(pre+k)]
                def order(v):
                    z=np.zeros(len(y))
                    z[ix]=v
                    return z[known,None]<=z[None,~known]
                for k in ("tangent_link","clipped","h_conjugate"):
                    primary &= order(column(k))
                diff &= order(column("h_conjugate")-column("identity_lr"))
                if prior is None:
                    view &= order(column("view_conditional"))
                else:
                    view &= order(column("shot_paired"))
                    other &= order(prior[size][ix,p[ix],int(bool(pre))])
            for kind,graph in (("primary",primary),("difference",primary&diff)):
                for group in (("view",) if prior is None else ("shot","both")):
                    reduced=graph&view
                    if group=="both":
                        reduced &= other
                    rule="review_"+("direct" if kind=="primary" else "difference")+("_conditional" if prior is None else "_paired")
                    accept=s[:,arms.index(pre+rule)]>=0
                    assert not (reduced&accept[known,None]&~accept[None,~known]).any()
                    bounds=necessary_errors(reduced,hit)
                    dual=fractional_bound(reduced,hit,method="highs-ipm")
                    result.append(dict(n=n,frontend=side,base=kind,before=int(graph.sum()),
                                before_hit=int(graph[hit].sum()),after_hit=int(reduced[hit].sum()),
                                **bounds,**dual,certified_FA=max(bounds["min_fa"],dual["dual_min_fa"])))
                    if prior is not None:
                        result[-1]["added"]=group
    return {"view_limits" if prior is None else "shot_limits":result}


def shot_bounds(frames,arms,y,ids):
    status=json.loads((VIEW_CONDITIONAL/"summary/status.json").read_text(encoding="utf8"))
    assert status["complete"]
    prior={}
    for n in SIZES:
        with np.load(VIEW_CONDITIONAL/f"osr/choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(f["ids"],ids) and f["names"].tolist()==frames[n][2]
            cols=[f["arms"].tolist().index(pre+"view_conditional") for pre in ("","dura_")]
            prior[n]=f["scores"][:,:,cols].copy()
    return additional_bounds(frames,arms,y,prior=prior)


def shot_contrasts(frames,arms,y,day,scene):
    extra=("live_direct_paired","floor_direct_paired","review_direct_none","review_difference_none",
           "review_difference_paired","review_joint_paired","review_direct_mapped","review_direct_native",
           "review_direct_permuted","review_direct_conditional","review_direct_mean","review_direct_mean_paired")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="review_direct_paired",seed=173,extra=extra)
    contrasts,groups,matches=[],[],[]
    rng=np.random.default_rng(173)
    for n,(full,actual,_,p) in frames.items():
        def col(key):
            return actual[:,arms.index(key)]
        for key in arms:
            if key.startswith("shot_"):
                assert np.array_equal(full[:,:,arms.index(key)],full[:,:,arms.index("dura_"+key)])
        hit=p==y
        known=y<n
        for prefix in ("","dura_"):
            np.testing.assert_allclose(col(prefix+"floor_direct_none"),col(prefix+"locked_clipped"))
            for name in ("paired","permuted","mean","conditional"):
                scores=[col(prefix+k+"_direct_"+name) for k in ("floor","review","live")]
                assert ((scores[0]<=scores[1])&(scores[1]<=scores[2])).all()
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,positive in (("hit",hit),("miss",known&~hit),("all",known)):
                mask=(positive|~known)&region
                if not (positive&region).any():
                    continue
                def measure(key):
                    return panel_auc(y[mask],n,col("shot_"+key)[mask])
                checks=[("mean_paired","mean"),("paired","permuted"),("joint","mean")]
                if tag=="all":
                    checks+=[("paired",k) for k in ("mapped","native","mean","conditional","correlation")]
                for key,control in checks:
                    a,b=measure(key),measure(control)
                    contrasts.append(dict(n=n,subset=tag,role=role,arm=key,control=control,
                                     auc=float(a.mean()),reference=float(b.mean()),**bootstrap(a-b,rng)))
        # Positive and negative records are compared only after nomination and final scoring.
        for role,mask in (("hit",hit),("wrong",known&~hit),("foreign",~known)):
            rows=np.flatnonzero(mask)
            for k in ("log_ratio","location","paired","mean","mean_paired","permuted","correlation"):
                t=full[rows,:,arms.index("shot_"+k)]
                v=t[np.arange(len(rows)),p[rows]]
                rival=(t.sum(1)-v)/(n-1.)
                row=dict(n=n,role=role,key=k,count=len(rows),median=float(np.median(v)),
                         mean=float(v.mean()),rival=float(rival.mean()),positive=int((v>=0.).sum()),
                         nominated_top=int((v==t.max(1)).sum()))
                if role!="foreign":
                    true=t[np.arange(len(rows)),y[rows]]
                    row.update(true_mean=float(true.mean()),true_median=float(np.median(true)),
                               true_top=int((true==t.max(1)).sum()),true_above=int((true>v).sum()))
                groups.append(row)
        for role,positive in (("hit",hit),("miss",known&~hit)):
            i,j=np.flatnonzero(positive),np.flatnonzero(~known)
            cells=y[i,None]*36+y[j]
            def same(x):
                return x[i,None]==x[None,j]
            mu=col("shot_location")
            close=np.abs(mu[i,None]-mu[None,j])<=.1
            nom=same(p)&same(day)
            for tag,mask in (("day_name",nom),("close",close),("day_name_close",nom&close),
                             ("day_name_scene",nom&same(scene))):
                row=dict(n=n,role=role,match=tag,possible=int(mask.size),pairs=int(mask.sum()),
                         positive_covered=int(mask.any(1).sum()),negative_covered=int(mask.any(0).sum()))
                if mask.any():
                    _,inv,num=np.unique(cells[mask],return_inverse=True,return_counts=True)
                    row["tx_pairs"]=int(len(num))
                    for k in ("mean","paired","mean_paired","permuted","conditional","joint"):
                        h=col("shot_"+k)
                        diff=(h[i,None]-h[None,j])[mask]
                        row[k]=float((np.bincount(inv,weights=(diff>0)+.5*(diff==0))/num).mean())
                matches.append(row)
    data.update(shot_auc=contrasts,shot_roles=groups,shot_match=matches)
    return data


def enrollment_contrasts(frames,arms,y,day,scene,records):
    """Score a prospective estimator against actual selected and all-claim log variances."""
    extra=("review_direct_paired","review_direct_proxy","review_direct_lagged","review_direct_actual",
           "review_direct_latest","review_direct_none","review_direct_mixed","review_direct_view",
           "review_difference_none","review_difference_calibrated","review_difference_mixed",
           "floor_direct_calibrated","live_direct_calibrated")
    data=renewal_diagnostics(frames,arms,y,day,scene,main="review_direct_calibrated",seed=174,extra=extra)
    offsets,paths,pairs=[],[],[]
    rng=np.random.default_rng(174)
    names=("calibrated","proxy","actual","latest","lagged","paired")
    for index,n in enumerate(SIZES):
        rec=records[index]
        assert rec["classes"]==n and rec["selection"]==rec["historical"]["selection"]
        observed=rec["selection"]
        assert observed["devices"]==n-6
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        for k in names+("log_ratio","location","mean","mean_calibrated"):
            assert np.array_equal(full[:,:,arms.index("shot_"+k)],full[:,:,arms.index("dura_shot_"+k)])
        chosen=col("shot_log_ratio")
        uniform=full[:,:,arms.index("shot_log_ratio")].mean(1)
        lift=chosen-uniform
        known=y<n
        right=p==y
        other=~known
        nxt=SIZES[index+1] if n<26 else None
        groups=[("all",other),("permanent",y>=26)]
        if nxt:
            groups.append(("incoming",other&(y<nxt)))
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,group in groups:
                mask=group&region
                ids,inv,counts=np.unique(y[mask],return_inverse=True,return_counts=True)
                average=np.bincount(inv,weights=lift[mask])/counts
                draw=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),5000)@average/len(ids)
                err=np.abs(draw-observed["offsets"][0])
                lo,hi=np.quantile(draw,[.025,.975])
                for k,estimate in zip(names,observed["offsets"],strict=True):
                    ll,hh=np.quantile(err-np.abs(draw-estimate),[.025,.975])
                    row=dict(n=n,role=role,subset=tag,arm=k,devices=len(ids),packets=int(mask.sum()),
                             predicted=float(estimate),observed=float(average.mean()),
                             uniform=float(uniform[mask].mean()),selected=float(chosen[mask].mean()),
                             absolute_error=abs(float(average.mean())-estimate),observed_lo=float(lo),
                             observed_hi=float(hi),delta_error_lo=float(ll),delta_error_hi=float(hh))
                    if role=="incoming":
                        row["arrival_replay"]=records[index+1]["selection"]["observed"]
                    offsets.append(row)
        # These are independent odds diagnostics, not thresholds for a deployed gate.
        for k,estimate in zip(names,observed["offsets"],strict=True):
            z=col("shot_"+k)
            original=col("shot_paired")
            truth=rec["shots"]["log_scales"]
            sign=np.sign(truth[0][0]-truth[1][0]-estimate)
            assert (np.diff(z[np.argsort(chosen)])*sign>=-1.e-10).all()
            record=dict(n=n,arm=k,orientation=int(sign))
            for role,region in (("hit",right),("wrong",known&~right),("foreign",other)):
                count=lambda e:int((region&e).sum())
                record[role]=int(region.sum())
                record[role+"_yes"]=count(z>=0)
                record[role+"_added"]=count((z>=0)&(original<0))
                record[role+"_removed"]=count((z<0)&(original>=0))
            for name,region in (("nominee",right),("all",known)):
                def losses(idx,positive):
                    raw=z[idx] if positive else -z[idx]
                    return np.array([np.exp(-2*np.logaddexp(0.,raw)).mean(),np.logaddexp(0.,-raw).mean()])
                brier,nll=.5*(losses(region,True)+losses(other,False))
                record[name+"_brier"]=float(brier)
                record[name+"_nll"]=float(nll)
            paths.append(record)
        for side,pre in (("current",""),("historical","dura_")):
            for role,mask in (("all",y>=0),("hit",right|other),("miss",~right)):
                def measure(k):
                    return panel_auc(y[mask],n,col(pre+k)[mask])
                checks=[("review_direct_mixed",k) for k in ("locked_clipped","review_direct_view",
                        "review_direct_calibrated","review_direct_raw_mix","review_direct_proxy_mix")]
                checks.extend([("review_difference_mixed","review_difference_none"),
                               ("review_difference_mixed","locked_clipped"),
                               ("review_difference_calibrated","review_difference_none")])
                for k,control in checks:
                    a,b=measure(k),measure(control)
                    pairs.append(dict(frontend=side,n=n,role=role,arm=k,control=control,
                                      auc=float(a.mean()),reference=float(b.mean()),**bootstrap(a-b,rng)))
    data.update(selection_offsets=offsets,selection_paths=paths,selection_joint=pairs)
    return data


def choice_diagnostics(frames,arms,y,day,scene,records):
    """Compare frozen packet-specific forecasts with the unmodified R174 constant and true choices."""
    from scipy.special import logsumexp
    extras=("review_direct_calibrated","review_direct_full","review_direct_prior",
            "review_direct_capped","review_direct_tilt","review_direct_centered","review_direct_lagged",
            "review_direct_paired","review_direct_mixed","review_difference_none","review_difference_mixed",
            "live_direct_soft","floor_direct_soft")
    main="review_direct_soft"
    data=renewal_diagnostics(frames,arms,y,day,scene,main=main,seed=175,extra=extras)
    metrics,subsets,contrasts=[],[],[]
    rng=np.random.default_rng(175)
    for index,n in enumerate(SIZES):
        rec=records[index]
        info=rec["choice"]
        assert rec["historical"]["choice"]==info and rec["classes"]==n
        assert info["previous"]==([1.,0.] if not index else records[index-1]["choice"]["soft"])
        full,s,_,p=frames[n]
        i=np.arange(len(y))
        def col(k):
            return s[:,arms.index(k)]
        def values(k):
            return full[:,:,arms.index(k)]
        for k in ("soft","full","prior","lagged","calibrated","paired","tilt"):
            assert np.array_equal(values("shot_"+k),values("dura_shot_"+k))
        z=values("shot_log_ratio")
        mu=values("shot_location")
        raw=np.stack((mu,z),axis=-1)
        centered=raw-raw.mean(1,keepdims=True)
        rms=np.sqrt((centered**2).mean(1,keepdims=True))
        X=np.divide(centered,rms,out=np.zeros_like(centered),where=rms>1.e-10)
        observed=z[i,p]-z.mean(1)
        constant=rec["selection"]["offsets"][0]
        theta=np.array(rec["shots"]["log_scales"])[:,0]
        hit=p==y
        foreign=y>=n
        subsets_day=[("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]
        for key,w in (("soft",info["soft"]),("full",info["full"]),("prior",[1.,0.]),
                      ("lagged",info["previous"]),("calibrated",[0.,0.])):
            logit=X@w
            lp=logit-logsumexp(logit,axis=1,keepdims=True)
            prob=np.exp(lp)
            own=(prob[i,p]-1./n)*observed*n/(n-1.)
            offset=((prob-1./n)*z).sum(1)
            if key=="calibrated":
                offset.fill(constant)
            def density(loc):
                q=z[i,p]-loc-np.log(n-1.)
                return 2.*q-2.*n*np.logaddexp(0.,q)
            np.testing.assert_allclose(density(theta[0])-density(theta[1]+offset),
                                       col("shot_"+key),atol=1.e-9)
            sq=(offset-observed)**2
            flat=(constant-observed)**2
            for tag,region in subsets_day:
                mask=region&foreign
                ids,inv,num=np.unique(y[mask],return_inverse=True,return_counts=True)
                avg=lambda arr:np.bincount(inv,weights=arr[mask])/num
                diff=avg(sq-flat)
                draws=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),5000)@diff/len(ids)
                lo,hi=np.quantile(draws,[.025,.975])
                item=dict(n=n,subset=tag,model=key,unknown=int(mask.sum()),predicted=float(avg(offset).mean()),
                        observed=float(avg(observed).mean()),bias=float(avg(offset-observed).mean()),
                        mse=float(avg(sq).mean()),delta_mse=float(diff.mean()),lo=float(lo),hi=float(hi),
                        mae=float(avg(abs(offset-observed)).mean()))
                if key!="calibrated":
                    first=logit==logit.max(1,keepdims=True)
                    item.update(logloss=float(avg(-lp[i,p]).mean()),
                                top=float(avg(first[i,p]/first.sum(1)).mean()))
                metrics.append(item)
            for role,mask in (("hit",hit),("wrong",~foreign&~hit),("foreign",foreign)):
                subsets.append(dict(n=n,role=role,model=key,count=int(mask.sum()),offset=float(offset[mask].mean()),
                              observed=float(observed[mask].mean()),direct=float(own[mask].mean()),
                              reversed=int((offset[mask]>theta[0]-theta[1]).sum()),
                              positive=int((col("shot_"+key)[mask]>=0).sum())))
        for role,group in (("hit",foreign|hit),("miss",~hit),("all",y>=0)):
            for tag,region in subsets_day:
                mask=group&region
                if not (mask&~foreign).any():
                    continue
                def auc(k):
                    return panel_auc(y[mask],n,col(k)[mask])
                checks=[("shot_"+k,"shot_calibrated") for k in ("soft","full","capped","tilt")]
                if role=="all":
                    for pre in ("","dura_"):
                        for model,ref in (("review_direct_mixed","locked_clipped"),
                                          ("review_difference_mixed","locked_clipped"),
                                          ("review_difference_mixed","review_difference_none"),
                                          ("review_difference_soft","review_difference_none")):
                            checks.append((pre+model,pre+ref))
                for a,b in checks:
                    left,right=auc(a),auc(b)
                    contrasts.append(dict(n=n,role=role,subset=tag,arm=a,control=b,auc=float(left.mean()),
                                      reference=float(right.mean()),**bootstrap(left-right,rng)))
    data.update(choice_mse=metrics,choice_groups=subsets,choice_auc=contrasts)
    return data


def frontend_stability(frames,arms,y,day,scene,policies,raw_checks=()):
    """Paired decision switches, admission transitions and rank overlap, after scoring."""
    scores,decisions,changes=[],[],[]
    rng=np.random.default_rng(175)
    panels=[("all",y>=0)]+[(str(k),a==k) for a in (day,scene) for k in np.unique(a)]

    def counts(group,left,right):
        a,b=left[group],right[group]
        return dict(total=len(a),both=int((a&b).sum()),pagr_only=int((a&~b).sum()),
                    dura_only=int((~a&b).sum()),neither=int((~a&~b).sum()))

    def credit(s,ip,im):
        return 1.+np.sign(s[ip,None]-s[None,im]).astype(np.float64)

    for i,n in enumerate(SIZES):
        old=SIZES[i-1] if i else 0
        _,bound,_,p=frames[n]
        for arm in policies+raw_checks:
            k,j=arms.index(arm),arms.index("dura_"+arm)
            a,b=bound[:,k],bound[:,j]
            if arm in raw_checks:
                assert np.array_equal(a,b)
            for key,use in panels:
                base=dict(n=n,arm=arm,subset=key)
                ip,im=use&(y<n),use&(y>=n)
                # A scene can contain unequal numbers of records per device.
                def weight(mask):
                    devices,inv,count=np.unique(y[mask],return_inverse=True,return_counts=True)
                    return 1./(len(devices)*count[inv])
                wp,wm=weight(ip),weight(im)
                def macro(values):
                    return float(wp@(values@wm))
                left,right=credit(a,ip,im),credit(b,ip,im)
                common=np.minimum(left,right)
                paired=panel_auc(y[use],n,a[use])-panel_auc(y[use],n,b[use])
                scores.append(dict(**base,pairs=left.size,pagr=.5*macro(left),
                                   dura=.5*macro(right),shared_credit=.5*macro(common),
                                   pagr_extra=.5*macro(left-common),
                                   dura_extra=.5*macro(right-common),
                                   strict_switch=macro(np.abs(left-right)==2),
                                   tied_either=macro((left==1)|(right==1)),
                                   **bootstrap(paired,rng)))
                if arm in raw_checks:
                    continue
                la,lb=a>=0,b>=0
                fixed=y>=SIZES[-1]
                for role,mask in (("hit",p==y),("wrong",(p!=y)&(y<n)),
                                  ("unknown",y>=n),("permanent",fixed)):
                    decisions.append(dict(**base,role=role,**counts(mask&use,la,lb)))
                if not old:
                    continue
                prior=frames[old][1]
                pa,pb=prior[:,k]>=0,prior[:,j]>=0
                addition=fixed&use
                arrived=(y>=old)&(y<n)&use
                for event,mask,l,r in (
                        ("gain",addition,~pa&la,~pb&lb),
                        ("removed",addition,pa&~la,pb&~lb),
                        ("gain_new",addition&(p>=old),~pa&la,~pb&lb),
                        ("gain_old",addition&(p<old),~pa&la,~pb&lb),
                        ("prior_rejected",arrived,~pa,~pb),
                        ("joint",arrived,~pa&la&(p==y),~pb&lb&(p==y))):
                    changes.append(dict(**base,event=event,**counts(mask,l,r)))
    return dict(frontend_rank=scores,frontend_decisions=decisions,frontend_transitions=changes)


def excluded_diagnostics(frames,arms,y,day,scene,records):
    """Decompose selection shifts and distinguish current guards from carried decisions."""
    main="review_direct_out"
    extras=("review_direct_calibrated","review_direct_soft","review_direct_full","review_direct_one",
            "review_direct_in_both","review_direct_out_soft","review_direct_out_mixed","review_direct_new_guard",
            "review_direct_guard_all","review_difference_out_mixed","review_difference_none",
            "live_direct_out","floor_direct_out")
    data=renewal_diagnostics(frames,arms,y,day,scene,main=main,seed=176,extra=extras)
    chosen=("locked_clipped","birth_uniform","review_direct_calibrated","review_direct_soft",
            main,"review_direct_new_guard","review_difference_out_mixed")
    data.update(frontend_stability(frames,arms,y,day,scene,chosen,("shot_out","shot_one","shot_in_both")))
    auc_rows,groups,guards=[],[],[]
    rng=np.random.default_rng(176)
    old=0
    for n,rec in zip(SIZES,records,strict=True):
        assert rec["classes"]==n and rec["excluded"]["old"]==old
        assert rec["excluded"]==rec["historical"]["excluded"]
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        hit,foreign=p==y,y>=n
        constant=rec["selection"]["offsets"][0]
        theta=np.array(rec["shots"]["log_scales"])[:,0]
        for key in ("shot_out","shot_out_soft","shot_in_both","shot_one","shot_tail",
                    "out_shift","out_shift_soft"):
            assert np.array_equal(full[:,:,arms.index(key)],full[:,:,arms.index("dura_"+key)])
        # Independent log-F evaluation on each nomination using the recorded scales.
        def density(loc):
            u=col("shot_log_ratio")-loc-np.log(n-1.)
            return 2.*u-2.*n*np.logaddexp(0.,u)
        shift=col("out_shift")
        for name,common,rival in (("out",shift,shift),("one",0.,shift),("calibrated",0.,0.),
                                  ("out_soft",col("out_shift_soft"),col("out_shift_soft"))):
            np.testing.assert_allclose(density(theta[0]+common)-density(theta[1]+constant+rival),
                                       col("shot_"+name),atol=1.e-9)
        for role,mask in (("hit",hit),("wrong",~foreign&~hit),("foreign",foreign)):
            groups.append(dict(n=n,role=role,count=int(mask.sum()),gap=float(theta[0]-theta[1]-constant),
                shift=float(shift[mask].mean()),sd=float(shift[mask].std()),
                one_reverse=int(((theta[0]<theta[1]+constant+shift)&mask).sum()),
                **{k:int((col("shot_"+k)[mask]>=0).sum()) for k in ("out","calibrated","one","in_both","full","tail")}))
        for role,group in (("hit",foreign|hit),("miss",~hit),("all",y>=0)):
            for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
                mask=region&group
                if not (mask&~foreign).any():
                    continue
                checks=[("shot_out","shot_"+k) for k in ("full","calibrated","one","in_both","out_soft")]
                if role=="all":
                    for pre in ("","dura_"):
                        checks.extend((pre+a,pre+b) for a,b in (
                            (main,"review_direct_soft"),(main,"review_direct_calibrated"),
                            (main,"locked_clipped"),("review_direct_new_guard",main),
                            ("review_difference_out_mixed","review_difference_none"),
                            ("review_difference_out_mixed","locked_clipped")))
                for a,b in checks:
                    left,right=[panel_auc(y[mask],n,col(k)[mask]) for k in (a,b)]
                    auc_rows.append(dict(n=n,role=role,subset=tag,arm=a,control=b,auc=float(left.mean()),
                                         reference=float(right.mean()),**bootstrap(left-right,rng)))
        for pre in ("","dura_"):
            left=col(pre+main)>=0
            right=col(pre+"review_direct_new_guard")>=0
            assert not (right&~left).any()
            if old:
                prior=frames[old][1]
                a=prior[:,arms.index(pre+main)]>=0
                b=prior[:,arms.index(pre+"review_direct_new_guard")]>=0
                fixed=y>=26
                fresh=(y>=old)&(y<n)
                for event,where,eligible in (("false_admit",fixed,np.ones_like(fixed)),
                                             ("gain",fixed,~a),("joint",fresh&hit,~a),
                                             ("correct",hit,np.ones_like(hit)),
                                             ("wrong",~hit&~foreign,np.ones_like(hit))):
                    before=left&eligible&where
                    after=right&where&(~b if event in ("gain","joint") else eligible)
                    current=before&~right&(p>=old)
                    carried=before&~right&(p<old)
                    changed=after&~before
                    assert before.sum()-current.sum()-carried.sum()+changed.sum()==after.sum()
                    guards.append(dict(n=n,arm=pre+main,event=event,before=int(before.sum()),
                                       denied_new=int(current.sum()),denied_old=int(carried.sum()),
                                       newly_eligible=int(changed.sum()),after=int(after.sum())))
        old=n
    data.update(excluded_auc=auc_rows,excluded_groups=groups,guard_effect=guards)
    return data


def disjoint_matched(y,p,positive,negative,u,v,rng,same_claim=False):
    """Device-uniform product measure, conditioned on equal single-win scores."""
    a,ia,na=np.unique(y[positive],return_inverse=True,return_counts=True)
    b,ib,nb=np.unique(y[negative],return_inverse=True,return_counts=True)
    equal=np.abs(u[positive,None]-u[None,negative])<1.e-12
    if same_claim:
        equal&=p[positive,None]==p[None,negative]
    if not equal.any():
        return dict(pairs=0)
    diff=v[positive,None]-v[None,negative]
    tie=np.abs(diff)<1.e-12
    credit=(diff>1.e-12)+.5*tie
    idx=(ia[:,None]*len(b)+ib[None,:]).ravel()
    def aggregate(z):
        cell=np.bincount(idx,weights=z.ravel(),minlength=len(a)*len(b))
        return cell.reshape(len(a),len(b))/(na[:,None]*nb[None,:])
    weight=aggregate(equal)
    num=aggregate(equal*credit)
    x=rng.multinomial(len(a),np.ones(len(a))/len(a),5000)
    z=rng.multinomial(len(b),np.ones(len(b))/len(b),5000)
    den=((x@weight)*z).sum(1)
    draws=((x@num)*z).sum(1)[den>0]/den[den>0]
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(pairs=int(equal.sum()),device_pairs=int((weight>0).sum()),
                tied=int((tie&equal).sum()),mass=float(weight.mean()),
                tie_rate=float(aggregate(tie&equal).sum()/weight.sum()),
                win=float(num.sum()/weight.sum()),lo=float(lo),hi=float(hi),resamples=len(draws))


def disjoint_limits(y,n,p,u,v,past_u,past_v):
    """No fitted decision. Equal observed vote keys have identical acceptance probability."""
    known=y<n
    hit=p==y
    # Use exact keys; rounding would exaggerate the overlap. Every device has 48 records.
    assert np.all(np.bincount(y)==48)
    B=hit.sum()/known.sum()
    result=[]
    for name,features in (("win",[u]),("double",[v]),("both",[u,v]),
                          ("both_and_old",[u,v,past_u,past_v])):
        keys,idx=np.unique(np.stack(features,axis=1),axis=0,return_inverse=True)
        idx=idx.reshape(-1)
        def hist(mask):
            return np.bincount(idx[mask],minlength=len(keys))/mask.sum()
        a,b,h=hist(known),hist(~known),hist(hit)
        joint=np.minimum(a,b).sum()
        correct=np.minimum(h,b).sum()
        # 1-C + 1-R >= joint, (B-A)/B + 1-R >= correct.
        result.append(dict(n=n,stat=name,bins=len(keys),shared=int(((a>0)&(b>0)).sum()),
                      B=float(B),overlap=float(joint),hit_overlap=float(correct),
                      required_hit_max=float(.1+.02/B),
                      bound_R=float(min(1.,1.1-joint,1.+.02/B-correct)),
                      bound_A_far10=float(B*min(1.,1.1-correct))))
    return result


def disjoint_orders():
    """Exhaust all strict merged support orders, independently count pairs by enumeration."""
    from itertools import combinations,permutations
    out=[]
    for k in (4,5):
        profile={}
        ij=list(permutations(range(k),2))
        for left in combinations(range(2*k),k):
            right=sorted(set(range(2*k))-set(left))
            wins=np.array(left)[:,None]>np.array(right)[None,:]
            s=int(wins.sum())
            v=sum(int(wins[i,j] and wins[h,l]) for i,h in ij for j,l in ij)
            assert v==s*s+s-(wins.sum(0)**2).sum()-(wins.sum(1)**2).sum()
            profile.setdefault(s,[]).append(v)
        for s,counts in sorted(profile.items()):
            out.append(dict(k=k,wins=s,orders=len(counts),distinct=len(set(counts)),
                        smallest=min(counts),largest=max(counts),denominator=len(ij)**2,
                        can_outrank=" ".join(str(t) for t in sorted(profile)
                                             if t>s and max(counts)>min(profile[t]))))
    return out


def disjoint_diagnostics(frames,arms,y,day,scene,records):
    main="review_direct_repeat"
    extras=("review_direct_out","review_direct_arrival","review_direct_separate","review_direct_win",
            "review_direct_twice","review_direct_complete","review_direct_quadratic","review_direct_win_mix",
            "review_direct_twice_mix","review_difference_repeat","review_difference_out",
            "live_direct_repeat","floor_direct_repeat")
    data=renewal_diagnostics(frames,arms,y,day,scene,main=main,seed=177,extra=extras)
    chosen=("locked_clipped","birth_uniform","review_direct_out",main,"review_direct_arrival",
            "review_direct_twice_mix","review_difference_repeat")
    data.update(frontend_stability(frames,arms,y,day,scene,chosen,("shot_repeat","shot_out","double_rate")))
    data.update(vote_limits=[],vote_orders=disjoint_orders())
    auc_rows,groups,matched=[],[],[]
    rng=np.random.default_rng(177)
    old=0
    for n,rec in zip(SIZES,records,strict=True):
        assert rec["classes"]==n and rec["votes"]==rec["historical"]["votes"]
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        hit,foreign=p==y,y>=n
        u,v=col("win_rate"),col("double_rate")
        data["vote_limits"].extend(disjoint_limits(y,n,p,u,v,col("old_win"),col("old_double")))
        for key in ("win_rate","double_rate","old_win","old_double","win_rival_old","win_gap","shot_separate"):
            assert np.array_equal(full[:,:,arms.index(key)],full[:,:,arms.index("dura_"+key)])
        assert np.all((u>=0)&(u<=1)&(v>=0)&(v<=u+1.e-12))
        # Only the first three features enter the conditional contrast.
        coef=np.array(rec["votes"]["conditional"])
        assert not coef[3:7].any()
        delta=np.stack((u,u*u,5.*(v-u*u)),axis=1)@coef[:3]+coef[7]
        np.testing.assert_allclose(delta,col("shot_separate"),atol=1.e-9)
        np.testing.assert_allclose(delta+col("shot_out"),col("shot_repeat"),atol=1.e-9)
        np.testing.assert_allclose(delta*((p>=old)&(old>0))+col("shot_out"),col("shot_arrival"),atol=1.e-9)
        for role,mask in (("hit",hit),("wrong",~foreign&~hit),("foreign",foreign),
                          ("new_hit",hit&(p>=old)&(old>0)),("new_fixed",(y>=26)&(p>=old)&(old>0))):
            if not mask.any():
                continue
            groups.append(dict(n=n,role=role,count=int(mask.sum()),u=float(u[mask].mean()),
                v=float(v[mask].mean()),d=float((5.*(v-u*u))[mask].mean()),delta=float(delta[mask].mean()),
                delta_sd=float(delta[mask].std()),old_rival=float(col("win_rival_old")[mask].mean()),
                u_old=float(col("old_win")[mask].mean()),v_old=float(col("old_double")[mask].mean()),
                saturated=int((u[mask]==1.).sum()),majority=int((u[mask]>.5).sum())))
        for tag,region in [("all",y>=0)]+[(str(vv),day==vv) for vv in np.unique(day)]:
            checks=[("all",hit,foreign,u,v,False),("same",hit,foreign,u,v,True)]
            if old:
                left,right=hit&(p>=old),(y>=26)&(p>=old)
                checks.extend([("new",left,right,u,v,False),
                               ("new_against_old",left,right,col("old_win"),col("old_double"),False)])
            for group,pa,pb,w,t,same in checks:
                matched.append(dict(n=n,subset=tag,role=group,
                             **disjoint_matched(y,p,pa&region,pb&region,w,t,rng,same)))
            for role,group in (("hit",foreign|hit),("miss",~hit),("all",y>=0)):
                mask=region&group
                if not (mask&~foreign).any():
                    continue
                pairs=[("double_rate","win_rate"),("shot_complete","shot_quadratic"),
                       ("shot_twice","shot_win"),("shot_repeat","shot_out"),("shot_win","shot_pooled"),
                       ("shot_win","shot_fixed"),("shot_win","shot_gap"),("shot_separate","shot_out")]
                if role=="all":
                    for pre in ("","dura_"):
                        pairs.extend((pre+a,pre+b) for a,b in (
                            (main,"review_direct_out"),(main,"locked_clipped"),
                            ("review_direct_arrival","review_direct_out"),
                            ("review_difference_repeat","review_difference_out"),
                            ("review_direct_twice_mix","review_direct_win_mix")))
                for a,b in pairs:
                    left,right=[panel_auc(y[mask],n,col(k)[mask]) for k in (a,b)]
                    auc_rows.append(dict(n=n,role=role,subset=tag,arm=a,control=b,auc=float(left.mean()),
                                         reference=float(right.mean()),**bootstrap(left-right,rng)))
        old=n
    data.update(vote_auc=auc_rows,vote_groups=groups,vote_matched=matched)
    return data


def paired_evidence(frames,arms,y,day,scene,main,seed,extras,chosen,raw_checks,comparisons):
    """Post-score contrasts. The two frontends use the same unmodified nominations."""
    data=renewal_diagnostics(frames,arms,y,day,scene,main=main,seed=seed,extra=extras)
    data.update(frontend_stability(frames,arms,y,day,scene,chosen,raw_checks))
    auc_rows=[]
    rng=np.random.default_rng(seed)
    for n in SIZES:
        _,s,_,p=frames[n]
        hit,foreign=p==y,y>=n
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,group in (("hit",foreign|hit),("miss",~hit),("all",y>=0)):
                mask=region&group
                if not (mask&~foreign).any():
                    continue
                tables={}
                for a,b in comparisons:
                    for k in (a,b):
                        if k not in tables:
                            tables[k]=panel_auc(y[mask],n,s[mask,arms.index(k)])
                    left,right=tables[a],tables[b]
                    auc_rows.append(dict(n=n,role=role,subset=tag,arm=a,control=b,auc=float(left.mean()),
                                         reference=float(right.mean()),**bootstrap(left-right,rng)))
    data.update(evidence_auc=auc_rows)
    return data


def scatter_diagnostics(frames,arms,y,day,scene,records):
    main="review_direct_pattern"
    extras=("review_direct_out","review_direct_arrival","review_direct_delta","review_direct_diagonal",
            "review_direct_full","review_direct_optimized","review_direct_permuted","review_direct_level_mix",
            "review_direct_full_mix","review_difference_pattern","review_difference_out",
            "live_direct_pattern","floor_direct_pattern")
    chosen=("locked_clipped","birth_uniform","review_direct_out",main,"review_direct_arrival",
            "review_direct_full_mix","review_difference_pattern")
    raw=("shot_full","shot_diagonal","shot_delta","shot_permuted","shot_block","shot_mapped","shot_native",
         "shot_pattern","shot_out","shot_optimized","scatter_level","scatter_cross","scatter_between")
    pairs=[("shot_full","shot_"+k) for k in ("diagonal","permuted","block","mapped","native")]
    pairs+=[("shot_optimized","shot_diagonal"),("shot_pattern","shot_out"),("shot_delta","shot_out")]
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"review_direct_out"),(main,"locked_clipped"),
                    ("review_direct_arrival","review_direct_out"),("review_difference_pattern","review_difference_out"),
                    ("review_direct_full_mix","review_direct_level_mix")))
    report=paired_evidence(frames,arms,y,day,scene,main,178,extras,chosen,raw,pairs)
    groups=[]
    old=0
    for n,rec in zip(SIZES,records,strict=True):
        assert rec["classes"]==n and rec["scatter"]==rec["historical"]["scatter"]
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        for k in raw:
            assert np.array_equal(full[:,:,arms.index(k)],full[:,:,arms.index("dura_"+k)])
        for a,b in (("shot_pattern","shot_out"),("shot_optimized","shot_diagonal")):
            np.testing.assert_allclose(col(a)-col(b),col("shot_delta"),atol=1.e-9)
        np.testing.assert_allclose(col("shot_arrival")-col("shot_out"),
                                   ((p>=old)&(old>0))*col("shot_delta"),atol=1.e-9)
        hit,foreign=p==y,y>=n
        for role,mask in (("hit",hit),("wrong",~hit&~foreign),("foreign",foreign),
                          ("new_hit",hit&(p>=old)&(old>0)),("new_fixed",(y>=26)&(p>=old)&(old>0))):
            if not mask.any():
                continue
            for k in raw:
                x=col(k)[mask]
                groups.append(dict(n=n,role=role,arm=k,count=len(x),mean=float(x.mean()),sd=float(x.std()),
                                   median=float(np.median(x)),positive=int((x>=0).sum())))
        old=n
    report.update(evidence_groups=groups)
    return report


def repeatability_diagnostics(frames,arms,y,day,scene,records):
    main="review_direct_member"
    extras=("review_direct_out","review_direct_arrival","review_direct_other","review_direct_dual",
            "review_direct_positive","review_direct_complete","review_direct_pooled","review_direct_location",
            "review_direct_strong","review_difference_member","review_difference_out",
            "live_direct_member","floor_direct_member")
    chosen=("locked_clipped","birth_uniform","review_direct_out",main,"review_direct_arrival",
            "review_direct_dual","review_difference_member")
    raw=("shot_other","shot_pooled","shot_location","shot_variance","shot_strong","shot_uniform",
         "shot_mapped","shot_native","shot_out","shot_member","peer_ratio","peer_between","peer_within","gallery_ratio")
    pairs=[("shot_other","shot_"+k) for k in ("pooled","location","variance","strong","uniform","mapped","native","out")]
    pairs.extend([("shot_member","shot_out"),("shot_dual","shot_out")])
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"review_direct_out"),(main,"locked_clipped"),
                    ("review_direct_arrival","review_direct_out"),("review_difference_member","review_difference_out"),
                    ("review_direct_dual","review_direct_out"),("review_direct_complete",main)))
    report=paired_evidence(frames,arms,y,day,scene,main,179,extras,chosen,raw,pairs)
    groups,drop=[],[]
    rng=np.random.default_rng(179)
    old=0
    for n,rec in zip(SIZES,records,strict=True):
        info=rec["repeatability"]
        assert rec["classes"]==n and info==rec["historical"]["repeatability"]
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        for k in raw:
            assert np.array_equal(full[:,:,arms.index(k)],full[:,:,arms.index("dura_"+k)])
        for i,(name,k) in enumerate((("peer_ratio",2),("gallery_ratio",3),("proxy_level",4),("peer_within",1))):
            score=(col(name)-info["center"][k])*info["slopes"][k]
            np.testing.assert_allclose(score,col(("shot_other","shot_pooled","shot_location","shot_variance")[i]),atol=1.e-9)
        np.testing.assert_allclose(col("peer_ratio"),col("peer_between")-col("peer_within"),atol=1.e-9)
        np.testing.assert_allclose(col("shot_member"),col("shot_out")+col("shot_other"),atol=1.e-9)
        hit,foreign=p==y,y>=n
        for role,mask in (("hit",hit),("wrong",~hit&~foreign),("foreign",foreign),
                          ("new_hit",hit&(p>=old)&(old>0)),("new_fixed",(y>=26)&(p>=old)&(old>0))):
            if not mask.any():
                continue
            for k in raw:
                x=col(k)[mask]
                groups.append(dict(n=n,role=role,arm=k,count=len(x),mean=float(x.mean()),sd=float(x.std()),
                                   median=float(np.median(x)),positive=int((x>=0).sum())))
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            mask=region&(hit|foreign)
            for role,mask in (("hit",mask),("miss",region&~hit)):
                if not (mask&~foreign).any():
                    continue
                auc=panel_auc(y[mask],n,col("shot_other")[mask])
                report["evidence_auc"].append(dict(n=n,role=role,subset=tag,arm="shot_other",
                    control="chance",auc=float(auc.mean()),reference=.5,**bootstrap(auc-.5,rng)))
            # Score-only omission diagnostic. Do not reveal a true identity to the verifier.
            ix=np.where(region&~foreign&~hit)[0]
            if not len(ix):
                continue
            eligible=np.arange(n)!=p[ix,None]
            rival=eligible&(np.arange(n)!=y[ix,None])
            ids,inv,mass=np.unique(y[ix],return_inverse=True,return_counts=True)
            weights=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),5000)/len(ids)
            for key in ("peer_between","peer_within","peer_ratio","shot_other"):
                table=full[ix,:,arms.index(key)]
                gap=table-table[np.arange(len(ix)),y[ix],None]
                win=(gap>0)+.5*(gap==0)
                def avg(v):
                    return np.bincount(inv,weights=(rival*v).sum(1)/(n-2))/mass
                rates=avg(win)
                lo,hi=np.quantile(weights@rates,[.025,.975])
                drop.append(dict(n=n,subset=tag,arm=key,records=len(ix),devices=len(ids),
                    mean_gap=float(avg(gap).mean()),win=float(rates.mean()),lo=float(lo),hi=float(hi)))
        old=n
    report.update(evidence_groups=groups,omission=drop)
    return report


def error_selection_diagnostics(frames,arms,y,day,scene,records):
    main="review_direct_selected"
    extras=("review_direct_out","review_direct_arrival","review_direct_natural","review_direct_forced",
            "review_direct_forced_temp","review_direct_member","review_direct_hard","review_direct_both",
            "review_direct_separate","review_difference_selected","review_difference_out",
            "live_direct_selected","floor_direct_selected")
    chosen=("locked_clipped","birth_uniform","review_direct_out",main,"review_direct_arrival",
            "review_direct_member","review_direct_separate")
    raw=("shot_natural","shot_forced_temp","shot_forced","shot_weighted","shot_hard","shot_both",
         "shot_out","shot_selected","shot_member","peer_ratio","peer_between","peer_within")
    pairs=[("shot_natural","shot_"+k) for k in ("forced","forced_temp","weighted","hard","both","within_only",
                                               "between_only","location_only","out")]
    pairs.extend([("shot_selected","shot_out"),("shot_selected","shot_member"),("shot_separate","shot_out")])
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"review_direct_out"),(main,"locked_clipped"),
                    (main,"review_direct_member"),("review_difference_selected","review_difference_out"),
                    ("review_direct_separate",main),("review_direct_arrival","review_direct_out")))
    report=paired_evidence(frames,arms,y,day,scene,main,180,extras,chosen,raw,pairs)
    calibration,changes=[],[]
    rng=np.random.default_rng(180)
    old=0
    for n,rec in zip(SIZES,records,strict=True):
        info=rec["error_selection"]
        assert rec["classes"]==n and info==rec["historical"]["error_selection"]
        full,s,_,p=frames[n]
        def col(k):
            return s[:,arms.index(k)]
        for k in raw:
            assert np.array_equal(full[:,:,arms.index(k)],full[:,:,arms.index("dura_"+k)])
        np.testing.assert_allclose(col("shot_selected"),col("shot_out")+col("shot_natural"),atol=1.e-9)
        np.testing.assert_allclose(col("shot_member"),col("shot_out")+col("shot_forced"),atol=1.e-9)
        np.testing.assert_allclose(col("shot_arrival")-col("shot_out"),((p>=old)&(old>0))*col("shot_natural"),atol=1.e-9)
        hit,foreign=p==y,y>=n
        wrong=~hit&~foreign
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            mask=region&~hit
            if not (mask&wrong).any():
                continue
            auc=panel_auc(y[mask],n,col("shot_natural")[mask])
            report["evidence_auc"].append(dict(n=n,role="miss",subset=tag,arm="shot_natural",
                control="chance",auc=float(auc.mean()),reference=.5,**bootstrap(auc-.5,rng)))
            actual=np.array([col(k)[region&wrong].mean()-col(k)[region&foreign].mean()
                             for k in ("peer_between","peer_within","peer_ratio")])
            for key in ("forced","weighted","forced_temp","natural","hard"):
                stat=info[key]
                if not stat["available"]:
                    continue
                fit=np.array(stat["gap"][:3])
                np.testing.assert_allclose((col("peer_ratio")-stat["center"])*stat["slope"],
                                           col("shot_"+key),atol=1.e-9)
                calibration.append(dict(n=n,subset=tag,model=key,beta=info["beta"],mass=stat["mass"],
                    effective=stat["effective_rows"],slope=stat["slope"],fit_between=fit[0],
                    fit_within=fit[1],fit_ratio=fit[2],observed_between=actual[0],observed_within=actual[1],
                    observed_ratio=actual[2],absolute_error=abs(fit[2]-actual[2])))
        for pre in ("","dura_"):
            for control in ("review_direct_out","review_direct_member"):
                before,after=col(pre+control)>=0,col(pre+main)>=0
                for label,mask in (("hit",hit),("wrong",wrong),("foreign",foreign),
                                   ("new_hit",hit&(old>0)&(p>=old)),("new_fixed",(y>=26)&(p>=old)&(old>0))):
                    changes.append(dict(n=n,arm=pre+main,control=pre+control,role=label,count=int(mask.sum()),
                              added=int((mask&~before&after).sum()),denied=int((mask&before&~after).sum())))
        old=n
    report.update(selection_fit=calibration,selection_changes=changes)
    return report


def selection_history_effect(frames,arms,y,day):
    """Contrast policy and evidence effects on the same nominations, no new decisions."""
    rng=np.random.default_rng(1807)
    rows,actions=[],[]
    old=0
    for n in SIZES:
        _,s,_,p=frames[n]
        foreign=y>=n
        hit=y==p
        for pre in ("","dura_"):
            def column(mode,stat):
                return s[:,arms.index(pre+mode+"_direct_"+stat)]
            for stat in ("out","selected"):
                floor,review,live=[column(mode,stat) for mode in ("floor","review","live")]
                assert (floor<=review+1.e-12).all() and (review<=live+1.e-12).all()
                assert np.array_equal(floor[p>=old],live[p>=old])
                for role,mask in (("hit",hit),("wrong",~hit&~foreign),("unknown",foreign),
                                  ("permanent",y>=26)):
                    actions.append(dict(n=n,frontend=pre or "pagr",stat=stat,role=role,records=int(mask.sum()),
                         live=int(((live>=0)&mask).sum()),floor=int(((floor>=0)&mask).sum()),
                         review=int(((review>=0)&mask).sum()),
                         reopened=int(((review>=0)&(floor<0)&mask).sum()),
                         kept_out=int(((live>=0)&(review<0)&mask).sum())))
            for subset,mask in [("all",y>=0)]+[(str(d),day==d) for d in np.unique(day)]:
                for role,group in (("all",y>=0),("hit",hit|foreign),("miss",~hit)):
                    region=group&mask
                    if not np.any(region&~foreign):
                        continue
                    def get(mode,stat):
                        return panel_auc(y[region],n,column(mode,stat)[region])
                    a,b=get("live","out"),get("live","selected")
                    for mode in ("live","review","floor"):
                        c,d=(a,b) if mode=="live" else (get(mode,"out"),get(mode,"selected"))
                        effect=d-c
                        history=effect-(b-a)
                        interaction=bootstrap(history,rng)
                        rows.append(dict(n=n,frontend=pre or "pagr",subset=subset,role=role,mode=mode,
                             baseline=float(c.mean()),current=float(d.mean()),**bootstrap(effect,rng),
                             interaction=interaction["delta"],interaction_lo=interaction["lo"],
                             interaction_hi=interaction["hi"]))
        old=n
    return dict(history_effect=rows,history_decisions=actions)


def transient_diagnostics(frames,arms,y,day,scene,records):
    main="review_direct_snapshot_selected"
    extras=("review_direct_out","review_direct_selected","review_direct_member","live_direct_selected",
            "review_direct_snapshot_member","review_direct_snapshot_separate",
            "review_direct_credit_selected","review_direct_debit_selected","review_direct_veto_selected",
            "floor_direct_snapshot_selected","review_difference_snapshot_selected","review_joint_snapshot_selected")
    chosen=("locked_clipped","birth_uniform","review_direct_out","review_direct_selected",
            main,"floor_direct_snapshot_selected","review_direct_credit_selected")
    raw=("shot_natural","shot_forced","shot_out","shot_both")
    pairs=[]
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"review_direct_selected"),(main,"review_direct_out"),
            (main,"live_direct_selected"),("floor_direct_snapshot_selected","floor_direct_selected"),
            ("review_direct_snapshot_member","review_direct_member"),
            ("review_direct_snapshot_separate","review_direct_separate"),
            ("review_difference_snapshot_selected","review_difference_selected"),
            ("review_direct_credit_selected","review_direct_out"),
            ("review_direct_debit_selected","review_direct_out")))
    report=paired_evidence(frames,arms,y,day,scene,main,181,extras,chosen,raw,pairs)
    counts=[]
    old=0
    for n in SIZES:
        table,s,_,p=frames[n]
        for pre in ("","dura_"):
            def col(k):
                return s[:,arms.index(pre+k)]
            def score(k):
                return table[:,:,arms.index(pre+k)]
            for mode in ("review","floor"):
                for link in ("direct","difference","joint"):
                    k=mode+"_"+link+"_"
                    for term in ("selected","member","separate"):
                        first=score(k+"snapshot_"+term)
                        second=score(k+term)
                        np.testing.assert_allclose(first[:,old:],second[:,old:],atol=1.e-12)
                        assert np.array_equal(first[:,old:]>=0,second[:,old:]>=0)
                        fixed=score(k+"out")
                        inc=score(k+"credit_"+term)
                        dec=score(k+"debit_"+term)
                        assert (inc>=fixed).all() and (dec<=fixed).all()
                        np.testing.assert_allclose(inc+dec-fixed,first,atol=1.e-12)
            for base in ("review_direct_selected","review_direct_out","live_direct_selected"):
                before,after=col(base),col(main)
                for role,group in (("hit",p==y),("miss",(p!=y)&(y<n)),("foreign",y>=n),("permanent",y>=26)):
                    for cohort,subset in (("past",p<old),("added",p>=old)):
                        mask=group&subset
                        if not mask.any():
                            continue
                        a,b=before[mask],after[mask]
                        counts.append(dict(n=n,arm=pre+main,control=pre+base,role=role,cohort=cohort,
                            records=len(a),raised=int((b-a>1.e-12).sum()),lowered=int((a-b>1.e-12).sum()),
                            added=int(((a<0)&(b>=0)).sum()),removed=int(((a>=0)&(b<0)).sum()),
                            mean=float((b-a).mean())))
        old=n
    report.update(history_adjustments=counts)
    return report


def oscillator_diagnostics(frames,arms,y,day,scene,records):
    from scipy.stats import rankdata
    main="locked_clock_extra"
    extra=("locked_clock_carrier","locked_clock_sample","locked_clock_joint",
           "locked_clock_pooled_extra","locked_clock_gaussian_extra",
           "review_direct_out","review_clock_extra","review_direct_snapshot_selected",
           "transient_clock_extra","clock_extra")
    chosen=("locked_clipped","birth_uniform",main,"locked_clock_carrier","locked_clock_joint")
    raw=tuple("clock_"+key for key in ("carrier","sample","joint","extra","pooled_carrier","pooled_sample",
                    "pooled_joint","pooled_extra","gaussian_extra","pooled_gaussian_extra"))
    pairs=[("clock_joint","clock_carrier"),("clock_extra","clock_sample"),
           ("clock_extra","clock_pooled_extra"),("clock_joint","clock_pooled_joint"),
           ("clock_carrier","clock_pooled_carrier"),("clock_extra","clock_gaussian_extra")]
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"locked_clipped"),("locked_clock_carrier","locked_clipped"),
            ("locked_clock_joint","locked_clock_carrier"),("review_clock_extra","review_direct_out"),
            ("transient_clock_extra","review_direct_snapshot_selected")))
    data=paired_evidence(frames,arms,y,day,scene,main,183,extra,chosen,raw,pairs)
    folder=OSCILLATOR/"osr"
    with np.load(folder/"observations.npz",allow_pickle=False) as f, np.load(folder/"choices-26.npz",allow_pickle=False) as t:
        assert np.array_equal(f["ids"],t["ids"])
        x,error=f["x"],f["error"]
    rng=np.random.default_rng(183)
    stability,identity=[],[]
    for n,record in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(folder/f"state-{n}.npz",allow_pickle=False) as state:
            assert tuple(state['names'])==tuple(names)
            bank=state["values"]
            se=state["errors"]
        assert n==record["classes"]
        for key in raw:
            assert np.array_equal(table[:,:,arms.index(key)],table[:,:,arms.index("dura_"+key)])
        for route,base in (("locked","locked_clipped"),("review","review_direct_out"),
                           ("transient","review_direct_snapshot_selected")):
            for pre in ("","dura_"):
                original=table[:,:,arms.index(pre+base)]
                for key in raw:
                    np.testing.assert_allclose(table[:,:,arms.index(pre+route+"_"+key)],
                            original+np.tanh(.5*table[:,:,arms.index(key)]),rtol=0.,atol=1.e-12)
        known=y<n
        for label,use in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,mask in (("hit",use&((p==y)|~known)),("all",use),("miss",use&(p!=y))):
                if not (known&mask).any():
                    continue
                for key in ("clock_carrier","clock_sample","clock_extra"):
                    auc=panel_auc(y[mask],n,s[mask,arms.index(key)])
                    data["evidence_auc"].append(dict(n=n,role=role,subset=label,arm=key,control="chance",
                          auc=float(auc.mean()),reference=.5,**bootstrap(auc-.5,rng)))
            for j,key in enumerate(("carrier","sample")):
                a=bank[:,:,j].mean(1)
                centers=np.array([x[(y==i)&use,j].mean() for i in range(n)])
                scatter=np.array([x[(y==i)&use,j].var(ddof=1) for i in range(n)])
                selected=known&use
                sd=np.sqrt(error[selected,j,j])
                centered=(x[selected,j]-a[y[selected]])
                stability.append(dict(n=n,subset=label,field=key,train_sd=float(a.std(ddof=1)),
                    query_sd=float(centers.std(ddof=1)),query_within=float(np.sqrt(scatter.mean())),
                    support_within=float(np.sqrt(bank[:,:,j].var(1,ddof=1).mean())),
                    predicted_std=float(np.sqrt(se[:,:,j,j].mean())),se_median=float(np.median(sd)),
                    se_p90=float(np.quantile(sd,.9)),bias=float((centers-a).mean()),
                    correlation=float(np.corrcoef(a,centers)[0,1]),
                    rank=float(np.corrcoef(rankdata(a),rankdata(centers))[0,1]),
                    median_gap=float(np.median(abs(centered))),rmse=float(np.sqrt(np.mean(centered**2)))))
            # How well does a score at the true name separate genuine observations from
            # the same packet at other names? This decomposition is scorer-side only.
            ix=np.flatnonzero(known&use)
            for key in ("clock_carrier","clock_sample","clock_extra","clock_joint"):
                z=table[ix,:,arms.index(key)]
                truth=z[np.arange(len(ix)),y[ix]]
                rivals=z[np.arange(n)!=y[ix,None]].reshape(len(ix),n-1)
                rank=(rivals<truth[:,None])+.5*(rivals==truth[:,None])
                identity.append(dict(n=n,subset=label,field=key,pairs=len(ix)*(n-1),
                    matched=float(rank.mean()),first=float(np.mean(truth>rivals.max(1))),
                    gap=float(np.median(truth-rivals.max(1)))))
    data.update(clock_stability=stability,clock_identity=identity)
    return data


def carrier_diagnostics(frames,arms,y,day,scene,records):
    from scipy.special import softmax,stdtr
    from scipy.stats import t
    main="locked_frequency_bounded"
    extra=tuple("locked_frequency_"+k for k in ("predictive","conflict","credit","relative","occupancy",
                "intersection","tail","fixed","fixed_discount","old","old_conflict","old_discount"))
    chosen=("locked_clipped","birth_uniform",main,"locked_frequency_predictive","locked_frequency_conflict")
    raw=tuple(k for k in arms if k.startswith("frequency_"))
    pairs=[("frequency_bounded","frequency_"+k) for k in ("predictive","conflict","relative","old","fixed_discount")]
    for pre in ("","dura_"):
        pairs.extend((pre+a,pre+b) for a,b in ((main,"locked_clipped"),(main,"locked_frequency_predictive"),
                    (main,"locked_frequency_conflict"),(main,"locked_frequency_old_discount"),
                    ("locked_frequency_conflict","locked_clipped"),("review_frequency_bounded","review_direct_out"),
                    ("transient_frequency_bounded","review_direct_snapshot_selected")))
    data=paired_evidence(frames,arms,y,day,scene,main,184,extra,chosen,raw,pairs)
    folder=CARRIER/"osr"
    with np.load(folder/"observations.npz",allow_pickle=False) as f, np.load(folder/"choices-26.npz",allow_pickle=False) as ref:
        assert np.array_equal(f["ids"],ref["ids"])
        x,e=f["x"][:,0],f["error"][:,0,0]
    rng=np.random.default_rng(184)
    calibration,events,crowding=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(folder/f"state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z,r=f["values"][:,:,0],f["errors"][:,:,0,0]
        info=rec["calibration"]
        noise=info["noise"]
        assert rec["classes"]==n
        for k in raw:
            assert np.array_equal(table[:,:,arms.index(k)],table[:,:,arms.index("dura_"+k)])
        def col(k):
            return s[:,arms.index(k)]
        ix=np.arange(len(x))
        L=table[:,:,arms.index("frequency_predictive")]
        prob=softmax(L,axis=1)
        bounded=np.minimum(0.,L)+prob*np.maximum(0.,L)
        np.testing.assert_allclose(bounded,table[:,:,arms.index("frequency_bounded")],atol=1.e-10)
        np.testing.assert_allclose(np.minimum(L,0.),table[:,:,arms.index("frequency_conflict")],atol=1.e-10)
        # Independent t4 likelihood reconstruction using the original enrollment record summaries.
        def loglike(a,b):
            W=1./(a+b*r)
            V=1./W.sum(1)
            m=(W*z).sum(1)*V
            between=max(0.,m.var(ddof=1)-V.mean())
            gain=between/(between+V)
            centers=m.mean()+gain*(m-m.mean())
            scale=np.sqrt((a+b*e[:,None]+gain*V)/2.)
            prior=np.sqrt((a+b*e+between)/2.)
            lp=t.logpdf(x[:,None],df=4,loc=centers,scale=scale)
            back=t.logpdf(x,df=4,loc=m.mean(),scale=prior)
            tail=2*stdtr(4,-abs((x[:,None]-centers)/scale))
            return lp,lp-back[:,None],tail
        a,b=noise["floor"],noise["multiplier"]
        lp,score,tail=loglike(a,b)
        fixed,static,alt=loglike(noise["empirical"],0.)
        np.testing.assert_allclose(score,L,atol=1.e-9)
        np.testing.assert_allclose(static,table[:,:,arms.index("frequency_fixed")],atol=1.e-9)
        known=y<n
        for tag,use in [("all",y>=0)]+[(str(v),a==v) for a in (day,scene) for v in np.unique(a)]:
            k=use&known
            d,idx,counts=np.unique(y[k],return_inverse=True,return_counts=True)
            def average(u):
                return np.bincount(idx,weights=u[k,y[k]])/counts
            learned,orig=-average(lp),-average(fixed)
            weights=rng.multinomial(len(d),np.ones(len(d))/len(d),5000)/len(d)
            lo,hi=np.quantile(weights@(learned-orig),[.025,.975])
            calibration.append(dict(n=n,subset=tag,devices=len(d),records=int(k.sum()),
                nll=float(learned.mean()),fixed_nll=float(orig.mean()),delta=float((learned-orig).mean()),
                lo=float(lo),hi=float(hi),tail05=float(average(tail<.05).mean()),
                fixed_tail05=float(average(alt<.05).mean()),floor=a,multiplier=b))
        for role,mask in (("hit",p==y),("miss",known&(p!=y)),("unknown",~known),("permanent",y>=26)):
            flag=L[ix,p]>0
            group=mask&flag
            comp=(L>0).sum(1)
            crowding.append(dict(n=n,role=role,count=int(mask.sum()),positive=int(group.sum()),
                only=int((group&(comp==1)).sum()),several=int((group&(comp>1)).sum()),
                effective=float((1./(prob[mask]**2).sum(1)).mean()),
                median_mass=float(np.median(prob[ix,p][group])) if group.any() else None,
                mean_margin=float(np.tanh(.5*L[ix,p][mask]).mean()),
                mean_discounted=float(np.tanh(.5*bounded[ix,p][mask]).mean()),
                tail=int((mask&(tail[ix,p]<.05)).sum())))
            for pre in ("","dura_"):
                after=col(pre+main)>=0
                for k in ("locked_clipped","locked_frequency_predictive","locked_frequency_conflict"):
                    before=col(pre+k)>=0
                    events.append(dict(n=n,role=role,arm=pre+main,control=pre+k,
                        gained=int((mask&after&~before).sum()),lost=int((mask&~after&before).sum()),
                        unchanged=int((mask&(after==before)).sum())))
    data.update(carrier_calibration=calibration,carrier_events=events,carrier_crowding=crowding)
    return data


def tilt_diagnostics(frames,arms,y,day,scene,records):
    from scipy.special import logsumexp
    main="locked_tilt_conditional"
    extra=tuple("locked_tilt_"+k for k in ("joint","true_only","foreign_only","unit","relative",
                "calibrated","absolute","negative","nomination","unselected","discount"))
    chosen=("locked_clipped","birth_uniform",main,"locked_tilt_true_only","locked_tilt_absolute")
    raw=tuple(k for k in arms if k.startswith("tilt_"))
    pairs=[("tilt_conditional","tilt_"+k) for k in ("true_only","absolute","relative","joint")]
    for pre in ("","dura_"):
        pairs.extend((pre+main,pre+"locked_tilt_"+k) for k in
                     ("true_only","absolute","relative","unit","joint","discount"))
        pairs.extend((pre+a,pre+b) for a,b in (("review_tilt_conditional","review_direct_out"),
                    ("transient_tilt_conditional","review_direct_snapshot_selected")))
    data=paired_evidence(frames,arms,y,day,scene,main,185,extra,chosen,raw,pairs)
    rng=np.random.default_rng(185)
    lift,stats,events=[],[],[]
    history=[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        a,b=info["genuine"],info["selected"]
        assert rec["classes"]==n and info["devices"]==n-6
        if n>6:
            assert info["history"][:-1]==history
            history=info["history"]
        with np.load(TILT/f"osr/state-{n}.npz",allow_pickle=False) as z:
            assert z["names"].tolist()==names and z["picks"].shape==(5*(n-6),)
            for h in history:
                v=z["picks"][5*(h["old"]-6):5*(h["size"]-6)]
                assert (v>=0).all() and (v<h["old"]).all()
        for k in raw:
            assert np.array_equal(table[:,:,arms.index(k)],table[:,:,arms.index("dura_"+k)])
        def col(k):
            return s[:,arms.index(k)]
        def physical(k):
            return table[:,:,arms.index("tilt_"+k)]
        L=physical("absolute")
        def g(t):
            return t*L-logsumexp(t*L,axis=1,keepdims=True)+np.log(n)
        np.testing.assert_allclose(physical("conditional"),g(a)-g(b),atol=1.e-10)
        np.testing.assert_allclose(physical("joint"),g(a)-g(b)+L-g(1.),atol=1.e-10)
        np.testing.assert_allclose(physical("nomination"),g(b),atol=1.e-10)
        known=y<n
        stats.append(dict(n=n,**{k:v for k,v in info.items() if k!="history"},
                          pre=history[-1]["pre"] if history else None,
                          pre_gain=history[-1]["pre_gain"] if history else None,
                          pre_unit=history[-1]["unit_gain"] if history else None))
        for role,mask in (("hit",p==y),("miss",known&(p!=y)),("unknown",~known),("permanent",y>=26)):
            for tag,use in [("all",y>=0)]+[(str(v),a1==v) for a1 in (day,scene) for v in np.unique(a1)]:
                k=use&mask
                if not k.any():
                    continue
                d,idx,counts=np.unique(y[k],return_inverse=True,return_counts=True)
                def average(u):
                    return np.bincount(idx,weights=u[k,p[k]])/counts
                fixed,selected,true=average(g(1.)),average(g(b)),average(g(a))
                weights=rng.multinomial(len(d),np.ones(len(d))/len(d),5000)/len(d)
                lo,hi=np.quantile(weights@selected,[.025,.975])
                delta_lo,delta_hi=np.quantile(weights@(true-selected),[.025,.975])
                lift.append(dict(n=n,subset=tag,role=role,count=int(k.sum()),devices=len(d),
                    true=float(true.mean()),selected=float(selected.mean()),lo=float(lo),hi=float(hi),
                    unit=float(fixed.mean()),delta=float((true-selected).mean()),
                    delta_lo=float(delta_lo),delta_hi=float(delta_hi),
                    first=float(average(L==L.max(1,keepdims=True)).mean()),
                    positive=float(average(physical("conditional")>0).mean())))
            for pre in ("","dura_"):
                after=col(pre+main)>=0
                for other in ("locked_clipped","locked_tilt_true_only","locked_tilt_absolute",
                              "locked_tilt_joint","locked_tilt_discount"):
                    before=col(pre+other)>=0
                    events.append(dict(n=n,role=role,arm=pre+main,control=pre+other,
                        gained=int((mask&after&~before).sum()),lost=int((mask&~after&before).sum()),
                        unchanged=int((mask&(after==before)).sum())))
    data.update(tilt_selection=lift,tilt_stats=stats,tilt_events=events)
    return data


def device_alignment(x,q,weights):
    """Channel-wise standard units from enrolled within-device variation; center under each draw."""
    s=np.maximum(x.var(1,ddof=1).mean(0),1.e-10)**.5
    a,b=x.mean(1)/s,q/s
    a=a-a.mean(0)
    b=b-b.mean(0)
    ma,mb=weights@a,weights@b
    dot=weights@(a*b).sum(1)-(ma*mb).sum(1)
    va=weights@(a*a).sum(1)-(ma*ma).sum(1)
    vb=weights@(b*b).sum(1)-(mb*mb).sum(1)
    value=dot/np.sqrt(np.maximum(va*vb,1.e-25))
    lo,hi=np.quantile(value[1:],[.025,.975])
    return dict(correlation=float(value[0]),lo=float(lo),hi=float(hi),dims=x.shape[2])


def coherence_diagnostics(frames,arms,y,day,scene,records):
    from scipy.stats import t
    main="locked_coherence_phase"
    raw=tuple(k for k in arms if k.startswith("coherence_"))
    extras=tuple("locked_"+k for k in raw if "locked_"+k!=main)
    chosen=("locked_clipped","birth_uniform",main,"locked_coherence_signed_phase","locked_coherence_quality")
    pairs=[("coherence_phase","coherence_"+k) for k in ("amplitude","quality","signed_phase","raw_phase","contrast")]
    for pre in ("","dura_"):
        pairs.extend((pre+main,pre+"locked_coherence_"+k) for k in ("raw_phase","amplitude","quality","signed_phase"))
        pairs.extend((pre+a,pre+b) for a,b in (("review_coherence_phase","review_direct_out"),
                     ("transient_coherence_phase","review_direct_snapshot_selected")))
    data=paired_evidence(frames,arms,y,day,scene,main,186,extras,chosen,raw,pairs)
    folder=COHERENCE/"osr"
    with np.load(folder/"observations.npz",allow_pickle=False) as f, np.load(folder/"choices-26.npz",allow_pickle=False) as ref:
        assert np.array_equal(f["ids"],ref["ids"])
        x,e=f["x"],f["error"]
    np.testing.assert_allclose(x[:,4:6],x[:,:2]-x[:,2:4],atol=1.e-10)
    rng=np.random.default_rng(186)
    centers,auc,changes=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(folder/f"state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z,r=f["values"],f["errors"]
        info=rec["calibration"]
        assert rec["classes"]==n
        for k in raw:
            assert np.array_equal(table[:,:,arms.index(k)],table[:,:,arms.index("dura_"+k)])
        coef=np.array(info["coefficients"])
        samples=z-r@coef
        probes=x-e@coef
        # Independently recompute the primary using the standardized Student distributions.
        mu=samples[:,:,:2].mean(1)
        w=samples[:,:,:2].var(1,ddof=1).mean(0).clip(1.e-10)
        between=(mu.var(0,ddof=1)-w/5.).clip(0.)
        g=between/(between+w/5.)
        q=probes[:,None,:2]
        post=t.logpdf(q,4,loc=g*mu+(1.-g)*mu.mean(0),scale=(.5*w*(1.+g/5.))**.5)
        null=t.logpdf(q,4,loc=mu.mean(0),scale=(.5*(w+between))**.5)
        np.testing.assert_allclose((post-null).mean(2),table[:,:,arms.index("coherence_phase")],atol=1.e-9)
        for tag,use in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            weights=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,5000)))/n
            for label,reg,obs in (("raw",z,x),("adjusted",samples,probes),("quality",r,e)):
                panel=np.array([obs[(y==j)&use].mean(0) for j in range(n)])
                cuts=(("quality",0,2),) if label=="quality" else (("phase",0,2),("amplitude",2,4),
                       ("contrast",4,6),("signed_phase",6,12),("signed_amplitude",12,18))
                for key,i,j in cuts:
                    frac=info[label+"_fraction"][i:j]
                    centers.append(dict(n=n,subset=tag,mode=label,group=key,fraction=float(np.mean(frac)),
                        **device_alignment(reg[:,:,i:j],panel[:,i:j],weights)))
            for role,keep in (("all",y>=0),("hit",(p==y)|(y>=n))):
                mask=use&keep
                for k in raw:
                    a=panel_auc(y[mask],n,s[mask,arms.index(k)])
                    auc.append(dict(n=n,subset=tag,role=role,arm=k,auc=float(a.mean()),**bootstrap(a-.5,rng)))
        for pre in ("","dura_"):
            after=s[:,arms.index(pre+main)]>=0
            before=s[:,arms.index(pre+"locked_clipped")]>=0
            for role,mask in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                changes.append(dict(n=n,role=role,arm=pre+main,gained=int((mask&after&~before).sum()),
                                lost=int((mask&~after&before).sum()),unchanged=int((mask&(after==before)).sum())))
    data.update(coherence_center=centers,coherence_auc=auc,coherence_events=changes)
    return data


def physical_evaluation(run,frames,arms,y,day,scene,records,main,seed,prefix,opponents,contrasts,*,distinct=False):
    """Compare fixed physical evidence under unchanged proposals, including previously rejected pairs."""
    stem=main.removeprefix("locked_")
    # A baseline such as tangent_link can share the stem without being an auxiliary rule.
    raw=tuple(k for k in arms if k.startswith(prefix) and "locked_"+k in arms)
    extra=tuple("locked_"+k for k in raw if k!=stem)
    chosen=("locked_clipped","birth_uniform",main,"locked_"+opponents[0],"locked_"+opponents[1])
    pairs=[(stem,k) for k in opponents]+list(contrasts)
    for pre in ("","dura_"):
        pairs.extend((pre+main,pre+"locked_"+k) for k in opponents)
        pairs.extend((pre+name+stem,pre+base) for name,base in
                     (("review_","review_direct_out"),("transient_","review_direct_snapshot_selected")))
    shared=() if distinct else raw
    if distinct:
        # Previous decisions are legitimate enrollment inputs; evaluate the two calibrations separately.
        pairs.extend(("dura_"+stem,"dura_"+k) for k in opponents)
        pairs.extend(("dura_"+a,"dura_"+b) for a,b in contrasts)
        raw=raw+tuple("dura_"+k for k in raw)
    data=paired_evidence(frames,arms,y,day,scene,main,seed,extra,chosen,shared,pairs)
    rng=np.random.default_rng(seed)
    auc,changes=[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert rec["classes"]==n and rec["query_count"]==len(y)
        mask=(p==y)|(y>=n)
        for k in shared:
            assert np.array_equal(table[:,:,arms.index(k)],table[:,:,arms.index("dura_"+k)])
        cohorts={"all":y>=0,"hit":mask}
        for pre,side in (("","current"),("dura_","historical")):
            after=s[:,arms.index(pre+main)]>=0
            before=s[:,arms.index(pre+"locked_clipped")]>=0
            cohorts[side+"_rejected"]=mask&~before
            for role,use in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                changes.append(dict(n=n,role=role,arm=pre+main,gained=int((use&after&~before).sum()),
                                lost=int((use&~after&before).sum()),unchanged=int((use&(after==before)).sum())))
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use in cohorts.items():
                keep=use&region
                if not (keep&(y<n)).any() or not (keep&(y>=n)).any():
                    continue
                for k in raw:
                    a=panel_auc(y[keep],n,s[keep,arms.index(k)])
                    sep=bootstrap(a-.5,rng)
                    auc.append(dict(n=n,subset=tag,role=role,arm=k,auc=float(a.mean()),
                        positive_devices=a.shape[0],negative_devices=a.shape[1],
                        lower=sep["lo"]+.5,upper=sep["hi"]+.5))
    data.update(physical_auc=auc,physical_events=changes)
    folder=run/"osr"
    with np.load(folder/"observations.npz",allow_pickle=False) as f,np.load(folder/"choices-26.npz",allow_pickle=False) as ref:
        assert np.array_equal(f["ids"],ref["ids"])
        return data,f["x"],f["error"]


def envelope_memory_diagnostics(frames,arms,y,day,scene,records):
    opponents=tuple("gmp_"+k for k in ("lead","static","image","marginal","equal_lag"))
    data,x,e=physical_evaluation(ENVELOPE_MEMORY,frames,arms,y,day,scene,records,"locked_gmp_lag",187,
                    "gmp_",opponents,(("gmp_static","gmp_image"),("gmp_all","gmp_lag")))
    rng=np.random.default_rng(187)
    stability,levels=[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(ENVELOPE_MEMORY/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z,r=f["values"],f["errors"]
        # Compute real and imaginary contributions independently.
        a=np.array(rec["calibration"]["floor"])
        b=np.array(rec["calibration"]["between"])
        weights=1./(a+r)
        v=1./weights.sum(1)
        g=b/(b+v)
        u=a+e[:,None,:]+g*v
        q=a+e+b
        den=num=0.
        for i in (0,11):
            centers=np.einsum("nkd,nkd->nd",z[:,:,i:i+11],weights)*v
            mu=centers.mean(0)
            den=den+(x[:,i:i+11]-mu)**2/q
            num=num+(x[:,None,i:i+11]-(mu+g*(centers-mu)))**2/u
        l=np.log(q[:,None,:]/u)+3.*(np.log1p(den[:,None,:])-np.log1p(num))
        for key,i,j in (("lag",2,5),("lead",5,8),("static",1,2),("image",0,1),("marginal",8,11)):
            np.testing.assert_allclose(l[:,:,i:j].mean(2),table[:,:,arms.index("gmp_"+key)],atol=1.e-9)
        for i,label in enumerate(("image","static","lag1","lag2","lag4","lead1","lead2","lead4",
                                  "marginal1","marginal2","marginal4")):
            stats=rec["calibration"]
            levels.append(dict(n=n,component=label,within=stats["within"][i],
                between=b[i],pooled_between=stats["pooled_between"][i],floor=a[i],
                enrollment_error=stats["measurement_median"][i],query_error=float(np.median(e[:,i])),
                posterior_weight=float(g[:,i].mean()),positive=bool(b[i]>0)))
        for tag,region in [("all",y>=0)]+[(str(vv),day==vv) for vv in np.unique(day)]:
            w=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,5000)))/n
            panel=np.array([x[(y==j)&region].mean(0) for j in range(n)])
            for key,i,j in (("lag",2,5),("lead",5,8),("static",1,2),("image",0,1),("marginal",8,11)):
                ix=np.r_[i:j,i+11:j+11]
                stability.append(dict(n=n,subset=tag,group=key,**device_alignment(z[:,:,ix],panel[:,ix],w)))
    data.update(memory_stability=stability,memory_variance=levels)
    return data


def integral_diagnostics(frames,arms,y,day,scene,records):
    from scipy.linalg import block_diag
    opponents=tuple("integral_"+k for k in ("diagonal","legacy_all","legacy","marginal","fixed",
                                  "static","no_within"))
    data,x,e=physical_evaluation(INTEGRAL,frames,arms,y,day,scene,records,"locked_integral_full",188,
                  "integral_",opponents,(("integral_past","integral_future"),))
    models,conditioning,checks=[],[],[]
    old,keys,ids=frozen_frames(ENVELOPE_MEMORY)
    with np.load(INTEGRAL/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        prior=old[n]
        assert prior[2]==names and np.array_equal(prior[3],p)
        for k,j in (("legacy","lag"),("marginal","marginal"),("image","image"),("legacy_all","all")):
            np.testing.assert_allclose(table[:,:,arms.index("integral_"+k)],prior[0][:,:,keys.index("gmp_"+j)],atol=1.e-9)
        with np.load(INTEGRAL/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z,r=f["values"],f["errors"]
        info=rec["calibration"]
        for item in info["models"]:
            assert item["after"]<=item["before"]+1.e-6
            models.append(dict(n=n,**item))
        w,b=[info["models"][0][k] for k in ("within","between")]
        scale=np.array(info["scale"])
        def sufficient(a,errors):
            H=(errors[:,:64]+1j*errors[:,64:128]).reshape(-1,8,8)*np.outer(scale,scale)
            return (H+H.swapaxes(1,2).conj())/2.,(a[:,:8]+1j*a[:,8:16])*scale
        def observation(H,h):
            # Equivalent whitened observations via the eigensystem, not an information-form score.
            u,V=np.linalg.eigh(H)
            D=np.sqrt(np.maximum(u,0.))[...,None]*V.conj().swapaxes(1,2)
            obs=(np.linalg.pinv(D.conj().swapaxes(1,2),rcond=1.e-10)@h[...,None])[...,0]
            return D,obs
        hs,fs=sufficient(z.reshape(-1,z.shape[2]),r.reshape(-1,r.shape[2]))
        hq,fq=sufficient(x,e)
        for role,H in (("support",hs),("query",hq)):
            d=H.diagonal(axis1=-2,axis2=-1).real**.5
            co=abs(H/(d[:,None,:]*d[:,:,None])-np.eye(8)).max((1,2))
            lam=np.linalg.eigvalsh(H)
            cond=np.sqrt(lam[:,-1]/np.maximum(lam[:,0],1.e-16))
            conditioning.append(dict(n=n,role=role,count=len(H),median_corr=float(np.median(co)),
                p90_corr=float(np.quantile(co,.9)),median_cond=float(np.median(cond)),p90_cond=float(np.quantile(cond,.9))))
        D,Y=observation(hs,fs)
        P,Q=[],[]
        for a,t in zip(D.reshape(n,5,8,8),Y.reshape(n,40),strict=True):
            design=np.vstack(a)
            noise=block_diag(*[np.eye(8)+w*k@k.conj().T for k in a])
            weight=design.conj().T@np.linalg.inv(noise+b*design@design.conj().T)
            P.append(weight@design)
            Q.append(weight@t)
        mu=np.linalg.solve(np.sum(P,axis=0),np.sum(Q,axis=0))
        mean=mu+b*(np.array(Q)-(np.array(P)@mu))
        post=b*np.eye(8)-b**2*np.array(P)
        choose=np.arange(0,len(x),54)
        D,Y=observation(hq[choose],fq[choose])
        def likelihood(mean,cov):
            DD=D[:,None]
            C=np.eye(8)+DD@(w*np.eye(8)+cov)@DD.swapaxes(-1,-2).conj()
            delta=Y[:,None,:,None]-DD@mean[...,None]
            q=np.linalg.solve(C,delta)
            return -np.linalg.slogdet(C)[1]-(q*delta.conj()).sum((-2,-1)).real
        expected=(likelihood(mean,post)-likelihood(mu,b*np.eye(8)))/8
        got=table[choose,:,arms.index("integral_full")]
        np.testing.assert_allclose(expected,got,rtol=2.e-7,atol=2.e-7)
        checks.append(dict(n=n,queries=len(choose),count=got.size,max_abs=float(abs(expected-got).max())))
    data.update(integral_models=models,integral_condition=conditioning,integral_dense=checks)
    return data


def selected_ranking(frames,arms,y,day,columns):
    """Restrict original transmitter weights to hits, optionally compare only the same nomination."""
    rows=[]
    for n in SIZES:
        _,s,_,p=frames[n]
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            counts=np.bincount(y[region],minlength=36)
            assert counts.min()>0
            for role,positive in (("hit",p==y),("miss",(y<n)&(p!=y)),("all",y<n)):
                left=positive&region
                right=(y>=n)&region
                if not left.any():
                    continue
                same=p[left,None]==p[None,right]
                w=1./(counts[y[left,None]]*counts[y[None,right]])
                via=w*same
                for k in columns:
                    d=s[left,arms.index(k)][:,None]-s[right,arms.index(k)]
                    gain=(d>0)+.5*(d==0)
                    rows.append(dict(n=n,subset=tag,role=role,arm=k,pairs=int(d.size),
                      same_pairs=int(same.sum()),share=float(via.sum()/w.sum()),
                      auc=float((gain*w).sum()/w.sum()),
                      same_auc=float((gain*via).sum()/via.sum()) if via.sum()>0 else None))
    return rows


def pool_diagnostics(frames,arms,y,day,scene,records):
    opponents=tuple("pool_"+k for k in ("old","match_gain","flat","uncentered","phase","memory","free"))
    data,x,e=physical_evaluation(POOL,frames,arms,y,day,scene,records,"locked_pool_selected",189,
                  "pool_",opponents,(("pool_true","pool_foreign"),))
    cols=["pool_selected","pool_old","pool_carrier","pool_match_gain","pool_pick_gain",
          "pool_phase","pool_memory","pool_equal","pool_free"]
    for pre in ("","dura_"):
        cols.extend(pre+k for k in ("locked_clipped","locked_pool_selected","locked_pool_old",
                                    "review_direct_snapshot_selected","transient_pool_selected"))
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    old,keys,ids=frozen_frames(TILT)
    with np.load(POOL/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    stats,terms,exposure=[],[],[]
    past=[]
    rng=np.random.default_rng(189)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        prior=old[n]
        assert prior[2]==names and np.array_equal(prior[3],p)
        def measure(k):
            return table[:,:,arms.index("pool_"+k)]
        np.testing.assert_allclose(measure("old"),prior[0][:,:,keys.index("tilt_conditional")],atol=1.e-9)
        np.testing.assert_allclose(measure("true")-measure("foreign"),measure("selected"),atol=1.e-9)
        np.testing.assert_allclose(measure("match_gain")-measure("pick_gain"),measure("selected"),atol=1.e-9)
        for key in ("true","foreign","carrier"):
            np.testing.assert_allclose(np.exp(measure(key)).mean(1),1.,atol=1.e-9)
        if n==6:
            np.testing.assert_array_equal(measure("selected"),np.zeros((len(y),6)))
        else:
            assert info["history"][:-1]==past
            past=info["history"]
        stats.append(dict(n=n,devices=info["devices"],before=past[-1]["increment"] if past else None,
                      sd=past[-1]["device_sd"] if past else None))
        for label,a,b in zip(info["labels"],info["genuine"]["selected"],info["selected"]["selected"],strict=True):
            terms.append(dict(n=n,component=label,genuine=a,selected=b,gap=a-b))
        for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,group in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n),("permanent",y>=26)):
                mask=group&region
                if not mask.any():
                    continue
                d,j,c=np.unique(y[mask],return_inverse=True,return_counts=True)
                def average(k):
                    return np.bincount(j,weights=measure(k)[mask,p[mask]])/c
                delta=average("pick_gain")
                weights=rng.multinomial(len(d),np.ones(len(d))/len(d),5000)/len(d)
                lo,hi=np.quantile(weights@delta,[.025,.975])
                exposure.append(dict(n=n,subset=tag,role=role,devices=len(d),count=int(mask.sum()),
                          gain=float(delta.mean()),lo=float(lo),hi=float(hi),
                          genuine=float(average("match_gain").mean()),increment=float(average("selected").mean())))
    data.update(pool_stats=stats,pool_coefficients=terms,pool_exposure=exposure)
    return data


def bispectrum_diagnostics(frames,arms,y,day,scene,records):
    from scipy.spatial.distance import cdist
    rivals=tuple("c8_"+k for k in ("power","magnitude","average","shifted","mismatch","time","pa"))
    data,x,e=physical_evaluation(BISPECTRUM,frames,arms,y,day,scene,records,"locked_c8_coupled",190,
            "c8_",rivals,(("c8_b11","c8_shifted"),("c8_b11","c8_mismatch")))
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,["c8_coupled","c8_power","c8_average",
            "c8_b11","c8_b12","c8_magnitude","c8_time","c8_pa",
            "locked_clipped","locked_c8_coupled","dura_locked_clipped","dura_locked_c8_coupled"])
    q=x.reshape(len(x),9,136,4,2)
    np.testing.assert_allclose(e,np.sqrt((q*q).sum((2,3,4))),atol=1.e-7)
    np.testing.assert_allclose(q[:,8,:,:,0],np.linalg.norm(q[:,4:6],axis=-1).mean(1),atol=3.e-6)
    def normalize(a):
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)
    alignment,checks=[],[]
    rng=np.random.default_rng(190)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(BISPECTRUM/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            a=f["values"].reshape(n,5,9,136,4,2)
        info=rec["calibration"]
        ids=np.arange(0,len(y),54)
        terms=[]
        weights=np.vstack((np.ones(n),rng.multinomial(n,np.ones(n)/n,5000)))/n
        for label,slot in (("time",slice(0,72)),("pa",slice(72,136))):
            for i,key in enumerate(info["components"]):
                z=normalize(a[:,:,i,slot].reshape(n,5,-1))
                probe=normalize(q[:,i,slot].reshape(len(y),-1))
                means=z.mean(1)
                mu=means.mean(0)
                w=max(((z-means[:,None])**2).sum()/(4*n),1.e-10)
                b=max(((means-mu)**2).sum()/(n-1)-w/5.,0.)
                g=b/(b+w/5.)
                assert abs(b/(b+w)-info[label+"_fraction"][i])<1.e-8
                if i in (4,5):
                    post=mu+g*(means-mu)
                    v=w*(1.+g/5.)
                    d=cdist(probe[ids],post,metric="sqeuclidean")
                    d0=cdist(probe[ids],mu[None],metric="sqeuclidean")
                    terms.append(.5*np.log((w+b)/v)+2.5*np.log((1.+d0/(2.*(w+b)))/(1.+d/(2.*v))))
                for tag,region in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
                    panel=np.array([probe[(y==j)&region].mean(0) for j in range(n)])
                    # Use centered Gram traces; no classwise sample weights are changed.
                    def inner(r,t):
                        gram=r@t.T
                        return weights@gram.diagonal()-(weights*(weights@gram)).sum(1)
                    corr=inner(means,panel)/np.sqrt(np.maximum(inner(means,means)*inner(panel,panel),1.e-24))
                    lo,hi=np.quantile(corr[1:],[.025,.975])
                    alignment.append(dict(n=n,subset=tag,group=key,branch=label,
                           support_fraction=float(b/(b+w)),correlation=float(corr[0]),lo=float(lo),hi=float(hi),
                           support_norm=info["support_norm"][i],query_norm=float(np.median(e[region,i]))))
        expected=np.mean(terms,axis=0)
        got=table[ids,:,arms.index("c8_coupled")]
        np.testing.assert_allclose(expected,got,atol=1.e-9)
        checks.append(dict(n=n,queries=len(ids),count=got.size,max_abs=float(abs(expected-got).max())))
    data.update(c8_alignment=alignment,c8_reconstruction=checks)
    return data


def haar_diagnostics(frames,arms,y,day,scene,records):
    from scipy.special import logsumexp
    rivals=tuple("haar_"+k for k in ("independent","mode","pair_mode","unaligned","mean","best"))
    data,x,e=physical_evaluation(HAAR,frames,arms,y,day,scene,records,"locked_haar_posterior",191,
            "haar_",rivals,(("haar_joint","haar_mean"),("haar_coherence","haar_pair_mode")))
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,["haar_posterior","haar_mode",
        "haar_independent","haar_mean","haar_coherence","haar_best","locked_clipped",
        "locked_haar_posterior","dura_locked_clipped","dura_locked_haar_posterior"])
    info,checks,role_scores=[],[],[]
    shifts=np.vstack((np.zeros(8**5,int),np.indices((8,)*5).reshape(5,-1)))
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-10)
    ids=np.arange(0,len(y),108)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(HAAR/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            a=f["values"].reshape(n,5,8,976)
        t=rec["calibration"]
        rho,d=t["rho"],t["dimension"]
        info.append(dict(n=n,**t,effective=float(np.exp(t["entropy"]))))
        # Independent reference gauge: the first support is fixed and the query rotates.
        def logm(m,v):
            R=np.eye(m)*(1.-rho)+rho
            P=np.linalg.inv(R)-np.eye(m)
            constant=-d/2.*(np.linalg.slogdet(R)[1]+P.trace())
            values=constant-d*P[0,1]*v
            return logsumexp(values,axis=-1)-np.log(values.shape[-1])
        expected=[]
        for device in a:
            z=np.vstack((device,x[ids].reshape(-1,8,976)))
            cross=np.stack([device.reshape(5,-1)@np.roll(z,-i,axis=1).reshape(len(z),-1).T for i in range(8)],axis=-1)
            base=sum(cross[i,j,(shifts[j]-shifts[i])%8] for i in range(5) for j in range(i+1,5))
            added=sum(cross[i,5:][:,(shifts[5]-shifts[i])%8] for i in range(5))
            expected.append(logm(6,base[None]+added)-logm(5,base[::8]))
        expected=np.stack(expected,axis=1)
        actual=table[ids,:,arms.index("haar_posterior")]
        np.testing.assert_allclose(expected,actual,rtol=1.e-7,atol=1.e-7)
        checks.append(dict(n=n,queries=len(ids),count=actual.size,max_abs=float(abs(expected-actual).max())))
        for group,mask in (("hit",p==y),("miss",(p!=y)&(y<n)),("unknown",y>=n)):
            for key in ("haar_posterior","haar_mode","haar_independent","haar_mean","haar_coherence",
                        "haar_unaligned","haar_pair_mode"):
                z=s[mask,arms.index(key)]
                role_scores.append(dict(n=n,role=group,arm=key,count=len(z),positive=int((z>0).sum()),
                    avg=float(z.mean()),median=float(np.median(z)),low=float(np.quantile(z,.1)),high=float(np.quantile(z,.9))))
    data.update(haar_registration=info,haar_verification=checks,haar_roles=role_scores)
    return data


def orbit_covariance_diagnostics(frames,arms,y,day,scene,records):
    from scipy.special import log_softmax
    rivals=tuple("orbitcov_"+k for k in ("plain","whitened","original","relative","nominal","genuine"))
    data,x,e=physical_evaluation(ORBITCOV,frames,arms,y,day,scene,records,"locked_orbitcov_selected",192,
            "orbitcov_",rivals,(("orbitcov_whitened","orbitcov_original"),
                 ("orbitcov_relative","orbitcov_relative_raw"),("orbitcov_mean","orbitcov_plain")))
    columns=["orbitcov_selected","orbitcov_plain","orbitcov_whitened","orbitcov_original","orbitcov_relative",
             "locked_clipped","locked_orbitcov_selected","dura_locked_clipped","dura_locked_orbitcov_selected"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,columns)
    old,keys,ids=frozen_frames(HAAR)
    with np.load(ORBITCOV/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    stats,score_rows,checks=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        prior=old[n]
        assert prior[2]==names and np.array_equal(prior[3],p)
        def u(k):
            return table[:,:,arms.index("orbitcov_"+k)]
        def col(k):
            return s[:,arms.index(k)]
        with np.load(ORBITCOV/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            temp=f["temperatures"]
            np.testing.assert_array_equal(temp,np.stack((info["true"],info["foreign"])))
        for i,(label,key,out) in enumerate((("raw","original","plain"),("white","whitened","selected"))):
            a,b=temp[:,i]
            value=u(key)
            expected=log_softmax(a*value,axis=1)-log_softmax(b*value,axis=1)
            np.testing.assert_allclose(expected,u(out),atol=1.e-9)
            stats.append(dict(n=n,mode=label,**info[label],gamma=info["gamma"],
                              a=float(a),b=float(b),gap=float(a-b)))
        diff=u("original")-prior[0][:,:,keys.index("haar_posterior")]
        checks.append(dict(n=n,count=diff.size,max_abs=float(abs(diff).max()),mean_abs=float(abs(diff).mean())))
        if n==6:
            np.testing.assert_array_equal(u("selected"),np.zeros((len(y),6)))
        for group,mask in (("hit",p==y),("miss",(p!=y)&(y<n)),("unknown",y>=n)):
            for k in ("original","whitened","relative","selected","plain"):
                z=col("orbitcov_"+k)[mask]
                score_rows.append(dict(n=n,role=group,arm=k,count=len(z),positive=int((z>0).sum()),
                    avg=float(z.mean()),median=float(np.median(z)),low=float(np.quantile(z,.1)),high=float(np.quantile(z,.9))))
    data.update(orbitcov_registration=stats,orbitcov_original=checks,orbitcov_roles=score_rows)
    return data


def matched_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("matched_"+k for k in ("original","count","gallery","unweighted","latest","raw_balanced"))
    data,_,_=physical_evaluation(MATCHED,frames,arms,y,day,scene,records,"locked_matched_balanced",193,
            "matched_",rivals,(("matched_count","matched_original"),("matched_raw_balanced","matched_raw_original")))
    names0=["matched_balanced","matched_original","matched_raw_balanced","matched_count","matched_gallery"]
    for pre in ("","dura_"):
        names0.extend(pre+k for k in ("locked_clipped","locked_matched_balanced","locked_matched_original"))
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,names0)
    old,keys,ids=frozen_frames(ORBITCOV)
    with np.load(MATCHED/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    stats,tests,checks=[],[],[]
    hist=[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        prior=old[n]
        assert prior[2]==names and np.array_equal(prior[3],p)
        with np.load(MATCHED/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            temps=f["temperatures"]
            np.testing.assert_array_equal(temps,info["params"])
        for pre,key,j in (("","selected",1),("raw_","plain",0)):
            def u(tag):
                return table[:,:,arms.index("matched_"+pre+tag)]
            a,h,v,b4,b5,last,neg=temps[:,j]
            stats.append(dict(n=n,mode="raw" if pre else "white",a=a,h=h,unweighted=v,b4=b4,b5=b5,
                     matched=h-b4,original=a-b5,library=h-a,shot=b5-b4,last=last-neg))
            np.testing.assert_allclose(u("balanced"),u("count")+u("gallery")-u("original"),atol=1.e-9)
            delta=u("original")-prior[0][:,:,keys.index("orbitcov_"+key)]
            checks.append(dict(n=n,mode=key,count=delta.size,max_abs=float(abs(delta).max())))
        if n>6:
            assert info["history"][:-1]==hist
            hist=info["history"]
            k=hist[-1]
            assert abs(k["positive"]*k["weight"]-k["negative"])<1.e-9
            tests.append(dict(n=n,old=k["old"],positive=k["positive"],foreign=k["negative"],weight=k["weight"],
                  raw_gain=k["held_gain"][0] if k["held_gain"] else None,
                  white_gain=k["held_gain"][1] if k["held_gain"] else None))
    data.update(matched_factors=stats,matched_arrivals=tests,matched_reference=checks)
    return data


def temporal_diagnostics(frames,arms,y,day,scene,records):
    from scipy.stats import invwishart
    rivals=tuple("spd_"+k for k in ("separate","diagonal","mean","fluctuation","time","pa","flat"))
    data,x,e=physical_evaluation(TEMPORAL,frames,arms,y,day,scene,records,"locked_spd_joint",194,
             "spd_",rivals,(("spd_mean","spd_fluctuation"),("spd_start","spd_tail")))
    columns=["spd_joint","spd_separate","spd_diagonal","spd_start","spd_repeat","spd_tail","spd_mean",
             "spd_fluctuation","spd_between","locked_clipped","locked_spd_joint","dura_locked_clipped","dura_locked_spd_joint"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,columns)
    check,stats,roles=[],[],[]
    Q=x.reshape(len(y),4,34,34)[:,:2].mean(1)
    ix=np.arange(0,len(y),216)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(TEMPORAL/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z=f["values"].reshape(n,5,4,34,34)[:,:,:2].mean(2)
        info=rec["calibration"]
        r=info["df"]
        np.testing.assert_allclose(table[:,:,arms.index("spd_joint")],sum(table[:,:,arms.index("spd_"+k)]
                      for k in ("start","repeat","tail","between")),atol=1.e-9)
        # Normalized density at one arbitrary SPD covariance cancels the sample likelihood.
        scale=(n*z.mean((0,1))+np.eye(34))*35./(n+1.)
        point=np.eye(34)
        def evidence(prior,nu):
            value=invwishart.logpdf(point,df=nu,scale=prior)
            return np.array([value-invwishart.logpdf(point,df=nu+r,scale=prior+r*q) for q in Q[ix]])
        base=evidence(scale,70)
        expected=np.stack([(evidence(scale+r*a.sum(0),70+5*r)-base)/r for a in z],axis=1)
        actual=table[ix,:,arms.index("spd_joint")]
        np.testing.assert_allclose(expected,actual,atol=1.e-8)
        check.append(dict(n=n,count=actual.size,max_abs=float(abs(expected-actual).max())))
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            qr=34**2/(Q[mask]**2).sum((1,2))
            stats.append(dict(n=n,subset=tag,df=r,enrollment=info["median_rank"],query=float(np.median(qr)),
                p10=float(np.quantile(qr,.1)),p90=float(np.quantile(qr,.9)),fraction=info["flat_fraction"]))
        for k in ("joint","separate","diagonal","between","time","pa","mean","fluctuation","flat"):
            for role,mask in (("hit",p==y),("miss",(p!=y)&(y<n)),("unknown",y>=n)):
                a=s[mask,arms.index("spd_"+k)]
                roles.append(dict(n=n,role=role,arm=k,count=len(a),positive=int((a>0).sum()),
                  median=float(np.median(a)),low=float(np.quantile(a,.1)),high=float(np.quantile(a,.9))))
    data.update(spd_check=check,spd_rank=stats,spd_roles=roles)
    return data


def pilot_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("pilot_"+k for k in ("isotropic","flat","projected","gain_fixed","diagonal","prior"))
    data,x,e=physical_evaluation(PILOT,frames,arms,y,day,scene,records,"locked_pilot_conditional",195,
             "pilot_",rivals,(("pilot_relative","pilot_conditional"),))
    cols=["pilot_conditional","pilot_isotropic","pilot_flat","pilot_gain_fixed","pilot_projected",
          "pilot_relative","locked_clipped","locked_pilot_conditional","dura_locked_clipped",
          "dura_locked_pilot_conditional"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    h=x[:,:12]+1j*x[:,60:72]
    ylong=x[:,12:60]+1j*x[:,72:]
    tones=np.r_[-26:0,1:27]
    mask=tones%4==0
    fourier=np.exp(2j*np.pi/80*(np.arange(204,252)[:,None]-240)*tones)
    direction=np.exp(-2j*np.pi/80*tones[:,None]*np.arange(-4,5))
    A=direction[mask]
    signs=np.array([1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
                    1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1])
    B=(fourier*signs/np.sqrt(52.))@direction
    geometry,predictions,levels,roles=[],[],[],[]
    for lo,hi in ((200,256),(204,256),(204,252),(208,252),(210,250)):
        F=np.exp(2j*np.pi/80*(np.arange(lo,hi)[:,None]-240)*tones)
        Q=np.linalg.qr(F[:,~mask],mode="complete")[0][:,40:]
        sv=np.linalg.svd(Q.conj().T@F[:,mask],compute_uv=False)
        geometry.append(dict(start=lo,stop=hi,retained=len(sv),norm=float(sv[0] if len(sv) else 0.),
                       ratio=float((sv[0] if len(sv) else 0.)/np.linalg.norm(F[:,mask],2))))
    rng=np.random.default_rng(195)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        np.testing.assert_allclose(info["retained"],geometry[2]["ratio"],atol=1.e-11)
        power=np.array(info["power"])
        assert len(power)==9 and (power>=0).all()
        for model in info["models"]:
            levels.append(dict(n=n,**model))
        def measure(taps):
            K=(A*taps)@A.conj().T
            T=K+e[:,0,None,None]*(12./160.)*np.eye(12)
            P=np.linalg.inv(T)
            d=P.diagonal(axis1=1,axis2=2).real
            r=(P@h[...,None])[:,:,0]/d
            nll=(abs(r)**2*d-np.log(d)).mean(1)
            mse=(abs(r)**2).mean(1)
            channel=(taps[:,None]*A.conj().T)@P@h[...,None]
            predicted=(B@channel)[:,:,0]
            tail=(abs(ylong-predicted)**2).mean(1)
            return mse,nll,tail
        tuned=measure(power)
        flat=measure(np.full_like(power,power.mean()))
        for tag,subset in [("all",y>=0)]+[(str(v),q==v) for q in (day,scene) for v in np.unique(q)]:
            d,j,c=np.unique(y[subset],return_inverse=True,return_counts=True)
            weights=rng.multinomial(len(d),np.ones(len(d))/len(d),5000)/len(d)
            for key,a,b in zip(("tone_mse","tone_nll","long_mse"),tuned,flat,strict=True):
                u,v=[np.bincount(j,weights=s0[subset])/c for s0 in (a,b)]
                lo,hi=np.quantile(weights@(u-v),[.025,.975])
                predictions.append(dict(n=n,subset=tag,metric=key,estimated=float(u.mean()),uniform=float(v.mean()),
                           delta=float((u-v).mean()),lo=float(lo),hi=float(hi),devices=len(d)))
        for k in ("conditional","isotropic","flat","gain_fixed","projected"):
            for role,use in (("hit",p==y),("miss",(p!=y)&(y<n)),("unknown",y>=n)):
                v=s[use,arms.index("pilot_"+k)]
                roles.append(dict(n=n,role=role,arm=k,count=len(v),positive=int((v>0).sum()),
                        median=float(np.median(v)),low=float(np.quantile(v,.1)),high=float(np.quantile(v,.9))))
    data.update(pilot_geometry=geometry,pilot_prediction=predictions,pilot_variance=levels,pilot_role=roles)
    return data


def finite_field_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("finite_"+k for k in ("inner","narrow","previous","interior","isotropic","no_gain","diagonal"))
    data,x,e=physical_evaluation(FINITE_FIELD,frames,arms,y,day,scene,records,"locked_finite_full",196,
                 "finite_",rivals,(("finite_narrow","finite_previous"),("finite_inner","finite_previous")))
    cols=["finite_full","finite_inner","finite_narrow","finite_previous","finite_interior","finite_relative",
          "locked_clipped","locked_finite_full","dura_locked_clipped","dura_locked_finite_full"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    prev,keys,ids=frozen_frames(PILOT)
    with np.load(FINITE_FIELD/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    h=x[:,:12]+1j*x[:,68:80]
    q=x[:,12:68]+1j*x[:,80:]
    time=np.arange(256)
    tones=np.r_[-26:0,1:27]
    mask=tones%4==0
    J=np.exp(2j*np.pi/80*(time[:,None]-240)*tones)
    a=np.array([1,-1,1,-1,-1,1,-1,-1,1,1,1,1])*(1.+1j)/np.sqrt(24.)
    b=np.array([1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
                1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1])/np.sqrt(52.)
    known=np.r_[J[:200,mask]@a,J[200:]@b,np.zeros(24)]
    taps=np.arange(-9,11)
    B=known[time[200:,None]-taps]
    A=np.exp(-2j*np.pi/80*tones[mask,None]*taps)
    summary,reference,effects=[],[],[]
    rng=np.random.default_rng(196)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prev[n][2] and np.array_equal(prev[n][3],p)
        diff=table[:,:,arms.index("finite_previous")]-prev[n][0][:,:,keys.index("pilot_conditional")]
        reference.append(dict(n=n,count=diff.size,delta=float(abs(diff).max()),
          flips=int(((prev[n][1][:,keys.index("locked_pilot_conditional")]>=0)!=(s[:,arms.index("locked_finite_previous")]>=0)).sum())))
        info=rec["calibration"]
        def forecast(power):
            cov=(A*power)@A.conj().T
            inv=np.linalg.inv(cov+e[:,0,None,None]*12./160.*np.eye(12))
            taps=(power[:,None]*A.conj().T)@inv@h[...,None]
            return np.abs(q-(B@taps)[:,:,0])**2
        full,narrow=[forecast(np.array(info[k])) for k in ("power","narrow")]
        for tag,mask0 in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            d,j,c=np.unique(y[mask0],return_inverse=True,return_counts=True)
            w=rng.multinomial(len(d),np.ones(len(d))/len(d),5000)/len(d)
            for name,lo,hi in (("total",0,56),("head",0,4),("inner",4,52),("tail",52,56),("interior",10,47)):
                l,r=[np.bincount(j,weights=u[mask0,lo:hi].mean(1))/c for u in (full,narrow)]
                low,high=np.quantile(w@(l-r),[.025,.975])
                summary.append(dict(n=n,subset=tag,part=name,full=float(l.mean()),narrow=float(r.mean()),
                                      delta=float((l-r).mean()),lo=float(low),hi=float(high)))
        def score(label):
            return s[:,arms.index("finite_"+label)]
        for role,mask0 in (("hit",p==y),("miss",(p!=y)&(y<n)),("unknown",y>=n)):
            entry=score("full")-score("inner")
            spread=score("inner")-score("previous")
            interaction=entry-(score("narrow")-score("previous"))
            effects.append(dict(n=n,role=role,count=int(mask0.sum()),boundary=float(entry[mask0].mean()),
                 response=float(spread[mask0].mean()),interaction=float(interaction[mask0].mean()),
                 positive=int(((score("full")>0)&mask0).sum())))
    data.update(finite_prediction=summary,finite_controls=reference,finite_effects=effects)
    return data


def field_gp_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("fieldgp_"+k for k in ("private","homogeneous","nonlinear","mixture","residual","fixed_prior","fit_error"))
    data,x,e=physical_evaluation(FIELD_GP,frames,arms,y,day,scene,records,"locked_fieldgp_hierarchy",197,
                     "fieldgp_",rivals,(("fieldgp_residual","fieldgp_fixed_prior"),))
    cols=["fieldgp_hierarchy","fieldgp_private","fieldgp_homogeneous","fieldgp_mixture",
          "fieldgp_residual","fieldgp_fit_error","fieldgp_variance","fieldgp_relative",
          "locked_clipped","locked_fieldgp_hierarchy","dura_locked_clipped","dura_locked_fieldgp_hierarchy"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    q=x[:,:12]+1j*x[:,68:80]
    Y=x[:,12:68]+1j*x[:,80:]
    stats,summary,checks=[],[],[]
    rng=np.random.default_rng(197)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        with np.load(FIELD_GP/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z=f["values"].reshape(-1,136)
            noise=f["errors"].ravel()
        h=z[:,:12]+1j*z[:,68:80]
        long=z[:,12:68]+1j*z[:,80:]
        for model in rec["calibration"]["models"]:
            assert model["after"]<=model["before"]+1.e-7
            a,b,c,d,g=model["coefficients"]
            stats.append(dict(n=n,scheme=model["mode"],shared=a,linear=b,cubic=c,
                 floor=d,noise=g,median_noise=float(g*np.median(noise)),steps=model["iterations"]))
        a,b,c,d,g=rec["calibration"]["models"][0]["coefficients"]
        assert c==0. and rec["calibration"]["models"][0]["mode"]=="hierarchy"
        L=h@h.conj().T/12.
        ids=np.arange(n*5)//5
        K=L*(a+b*(ids[:,None]==ids))+np.diag(d+g*noise)
        k=q@h.conj().T/12.
        var=(a+b)*(abs(q)**2).mean(1)+d+g*e[:,0]
        def predict(j):
            cross=k*(a+b*(ids==j))
            gain=np.linalg.solve(K,cross.conj().T).conj().T
            mu=gain@long
            power=var-(gain*cross.conj()).sum(1).real
            return (abs(Y-mu)**2).mean(1),power
        u,w=predict(-1)
        err,v=np.stack([predict(j) for j in range(n)],axis=-1)
        expected=np.log(w[:,None]/v)+u[:,None]/w[:,None]-err/v
        actual=table[:,:,arms.index("fieldgp_hierarchy")]
        np.testing.assert_allclose(actual,expected,atol=1.e-8,rtol=1.e-8)
        checks.append(dict(n=n,count=actual.size,max_abs=float(abs(expected-actual).max())))
        for tag,region in [("all",y>=0)]+[(str(z0),day==z0) for z0 in np.unique(day)]:
            for group,mask,claim in (("true",y<n,y),("known",y<n,p),("hit",p==y,p),("miss",(p!=y)&(y<n),p),
                  ("unknown",y>=n,p),("permanent",y>=26,p)):
                use=region&mask
                if not use.any():
                    continue
                dev,ix,count=np.unique(y[use],return_inverse=True,return_counts=True)
                avg=lambda a:np.bincount(ix,weights=a)/count
                left,right=avg(err[use,claim[use]]),avg(u[use])
                weight=rng.multinomial(len(dev),np.ones(len(dev))/len(dev),5000)/len(dev)
                lo,hi=np.quantile(weight@(left-right),[.025,.975])
                summary.append(dict(n=n,role=group,subset=tag,records=int(use.sum()),devices=len(dev),
                   shared=float(right.mean()),named=float(left.mean()),delta=float((left-right).mean()),
                   lo=float(lo),hi=float(hi),variance=float(avg(v[use,claim[use]]).mean()),
                   null_variance=float(avg(w[use]).mean()),log_gain=float(avg(actual[use,claim[use]]).mean())))
    data.update(gp_parameters=stats,gp_dense=checks,gp_response=summary)
    return data


def matrix_gp_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("matrixgp_"+k for k in ("classic","diagonal","spherical","real","plug","fixed","equal_variance"))
    data,x,e=physical_evaluation(MATRIXGP,frames,arms,y,day,scene,records,"locked_matrixgp_student",198,
        "matrixgp_",rivals,(("matrixgp_plug","matrixgp_classic"),("matrixgp_spherical","matrixgp_classic")))
    cols=["matrixgp_student","matrixgp_classic","matrixgp_plug","matrixgp_diagonal","matrixgp_spherical",
          "matrixgp_relative","locked_clipped","locked_matrixgp_student","dura_locked_clipped",
          "dura_locked_matrixgp_student"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    old,keys,ids=frozen_frames(FIELD_GP)
    with np.load(MATRIXGP/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    q=x[:,:12]+1j*x[:,68:80]
    Y=x[:,12:68]+1j*x[:,80:]
    stats,groups,checks=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert old[n][2]==names and np.array_equal(old[n][3],p)
        control=table[:,:,arms.index("matrixgp_classic")]-old[n][0][:,:,keys.index("fieldgp_hierarchy")]
        with np.load(MATRIXGP/f"osr/state-{n}.npz",allow_pickle=False) as f:
            assert f["names"].tolist()==names
            z=f["values"].reshape(-1,136)
            noise=f["errors"].ravel()
        h=z[:,:12]+1j*z[:,68:80]
        target=z[:,12:68]+1j*z[:,80:]
        info=rec["calibration"]
        a,b,c,d,g=info["calibration"]["coefficients"]
        label=np.arange(len(z))//5
        K=(h@h.conj().T/12.)*(a+b*(label[:,None]==label))+np.diag(d+g*noise)
        psi=target.conj().T@np.linalg.solve(K,target)+info["kappa"]*np.eye(56)
        L=np.linalg.cholesky(psi)
        mass=len(z)+info["kappa"]
        ratio=float(psi.trace().real/(56*mass))
        stats.append(dict(n=n,kappa=info["kappa"],fraction=info["off_diagonal"],rank=info["rank"],
                 multiplier=ratio,log_gain=info["objective"]["fixed"]-info["objective"]["estimated"]))
        k=q@h.conj().T/12.
        var=(a+b)*(abs(q)**2).mean(1)+d+g*e[:,0]
        def predict(j):
            cross=k*(a+b*(label==j))
            gain=np.linalg.solve(K,cross.conj().T).conj().T
            residual=Y-gain@target
            v=var-(gain*cross.conj()).sum(1).real
            t=(abs(np.linalg.solve(L,residual.conj().T))**2).sum(0)
            value=-np.log(v)-(mass+57.)/56.*np.log1p(t/v)
            return value,(abs(residual)**2).mean(1),v
        null,base,u=predict(-1)
        values,sq,v=np.stack([predict(j) for j in range(n)],axis=-1)
        classic=table[:,:,arms.index("matrixgp_classic")]
        main=table[:,:,arms.index("matrixgp_student")]
        expected=values-null[:,None]
        np.testing.assert_allclose(expected,main,atol=1.e-8,rtol=1.e-8)
        checks.append(dict(n=n,count=main.size,max_abs=float(abs(expected-main).max()),
                           previous=float(abs(control).max())))
        for tag,mask in [("all",y>=0)]+[(str(v0),day==v0) for v0 in np.unique(day)]:
            for role,use,j in (("true",y<n,y),("hit",p==y,p),("miss",(y<n)&(p!=y),p),("unknown",y>=n,p)):
                take=mask&use
                if not take.any():
                    continue
                _,ix,count=np.unique(y[take],return_inverse=True,return_counts=True)
                def avg(t):
                    return float(np.mean(np.bincount(ix,weights=t)/count))
                def named(t):
                    return avg(t[take,j[take]])
                groups.append(dict(n=n,subset=tag,role=role,rows=int(take.sum()),null_mse=avg(base[take]),
                     mse=named(sq),null_variance=avg(u[take]),variance=named(v),matrix_null=ratio*avg(u[take]),
                     matrix_named=ratio*named(v),classic=named(classic),student=named(main),
                     positive_before=named(np.maximum(classic,0.)),positive_after=named(np.maximum(main,0.))))
    data.update(matrix_parameters=stats,matrix_exposure=groups,matrix_reconstruction=checks)
    return data


def innovation_diagnostics(frames,arms,y,day,scene,records):
    from scipy.stats import t
    rivals=tuple("innov_"+k for k in ("ordinary","classic","plain","free","absolute","signed","variance","common"))
    data,_,_=physical_evaluation(INNOVATION,frames,arms,y,day,scene,records,"locked_innov_selected",199,
                 "innov_",rivals,(("innov_signed","innov_classic"),("innov_energy","innov_variance")))
    cols=["innov_selected","innov_signed","innov_classic","innov_ordinary","innov_plain","innov_free",
          "innov_common","locked_innov_selected","locked_clipped","dura_locked_innov_selected","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    prior,keys,ids=frozen_frames(FIELD_GP)
    with np.load(INNOVATION/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    stats,forecasts,checks=[],[],[]
    history=[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]
        assert info["history"][:len(history)]==history
        history=info["history"]
        if n>6:
            assert history[-1]["n"]==n
        for i,k in enumerate(info["fields"]):
            a,b,v=np.array(info["selected"])[:,i]
            stats.append(dict(n=n,field=k,true=a,selected=b,random=info["ordinary"][1][i],variance=v,
                       latest=history[-1]["selected"][i] if history else None,
                       unrestricted=history[-1]["average"][i] if history else None))
        T=table[:,:,arms.index("innov_signed")]
        expected=None
        for name,ctrl in (("selected","selected"),("ordinary","ordinary")):
            a,b,v=np.array(info[name])[:,0]
            left=t.logpdf(T,4,loc=a,scale=np.sqrt(v/2.))
            right=t.logpdf(T,4,loc=b,scale=np.sqrt(v/2.))
            delta=table[:,:,arms.index("innov_"+ctrl)]-(left-right)
            np.testing.assert_allclose(delta,0.,atol=1.e-9)
            if name=="selected":
                expected=abs(delta).max()
        base=table[:,:,arms.index("innov_classic")]-prior[n][0][:,:,keys.index("fieldgp_hierarchy")]
        checks.append(dict(n=n,count=T.size,posterior=float(expected),previous=float(abs(base).max())))
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use,j in (("true",y<n,y),("hit",p==y,p),("miss",(y<n)&(p!=y),p),("unknown",y>=n,p)):
                keep=mask&use
                if not keep.any():
                    continue
                d,ix,count=np.unique(y[keep],return_inverse=True,return_counts=True)
                def avg(z):
                    return float((np.bincount(ix,weights=z)/count).mean())
                u=T[keep,j[keep]]
                tail=t.ppf(.95,111)
                forecasts.append(dict(n=n,subset=tag,role=role,count=len(u),devices=len(d),
                    t=avg(u),random_t=avg(T[keep].mean(1)),positive=avg(u>0),tail=avg(u>tail),
                    any_tail=avg((T[keep]>tail).mean(1)),gain=avg(s[keep,arms.index("innov_selected")])
                    if role!="true" else avg(table[keep,y[keep],arms.index("innov_selected")])))
    data.update(innovation_factors=stats,innovation_groups=forecasts,innovation_checks=checks)
    return data


def relation_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("relation_"+k for k in ("named","native","physical","linear","peak","others",
                   "interaction","drop_clock","drop_projection"))
    data,_,_=physical_evaluation(RELATION,frames,arms,y,day,scene,records,"locked_relation_member",200,
                "relation_",rivals,(("relation_named","relation_named_native"),("relation_named","relation_named_linear")))
    cols=["relation_member","relation_named","relation_native","relation_physical","relation_linear",
          "relation_peak","relation_others","locked_relation_member","locked_clipped","dura_locked_relation_member",
          "dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    training,groups,checks,aucs=[],[],[],[]
    rng=np.random.default_rng(2001)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        assert info["true_count"]==5*n and info["wrong_count"]==5*n*(n-1)
        for h in info["records"]:
            assert h["stationarity"]<1.e-9 and abs(h["positive"]+h["negative"])<1.e-9
            cols0=h["coefficients"]
            training.append(dict(n=n,block=h["block"],mode=h["mode"],dimension=h["dimension"],
             positive=h["positive"],negative=h["negative"],norm=h["norm"],stationarity=h["stationarity"],
             linear_norm=float(np.linalg.norm(cols0))))
        z=table[:,:,arms.index("relation_named")]
        cap=np.log(n+1.)
        assert abs(z).max()<=cap+1.e-9
        a=np.exp(z)
        diff=table[:,:,arms.index("relation_member")]-np.log(a.mean(1,keepdims=True))
        removed=table[:,:,arms.index("relation_others")]
        check=np.log(np.column_stack([np.delete(a,i,axis=1).mean(1) for i in range(n)]))
        assert abs(diff).max()<1.e-9 and abs(removed-check).max()<1.e-9
        checks.append(dict(n=n,count=z.size,mean_error=float(abs(diff).max()),other_error=float(abs(removed-check).max())))
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                keep=mask&use
                if not keep.any():
                    continue
                d,inv,count=np.unique(y[keep],return_inverse=True,return_counts=True)
                def avg(q):
                    return float((np.bincount(inv,weights=q)/count).mean())
                actual=z[keep,p[keep]]
                groups.append(dict(n=n,subset=tag,role=role,devices=len(d),count=int(keep.sum()),
                   member=avg(np.log(a[keep].mean(1))),named=avg(actual),others=avg(removed[keep,p[keep]]),
                   positive=avg(a[keep].mean(1)>=1.),same_peak=avg(p[keep]==z[keep].argmax(1)),
                   peak_true=avg(y[keep]==z[keep].argmax(1)) if role!="unknown" else None,
                   true=avg(z[keep,y[keep]]) if role!="unknown" else None,
                   max_clip=avg(z[keep].max(1)>=cap-1.e-10),
                   min_clip=avg((z[keep]<=-cap+1.e-10).mean(1)),
                   fraction=avg(a[keep,p[keep]]/a[keep].sum(1))))
            take=mask&((y>=n)|((y<n)&(p!=y)))
            if not (take&(y<n)).any() or not (take&(y>=n)).any():
                continue
            base=panel_auc(y[take],n,s[take,arms.index("relation_named")])
            for k in cols:
                pair=panel_auc(y[take],n,s[take,arms.index(k)])
                interval=bootstrap(pair-base,rng)
                aucs.append(dict(n=n,subset=tag,arm=k,auc=float(pair.mean()),reference=float(base.mean()),
                             delta=float((pair-base).mean()),lo=interval["lo"],hi=interval["hi"],
                             devices=pair.shape[0],neg=pair.shape[1]))
    data.update(relation_training=training,relation_roles=groups,relation_checks=checks,relation_miss=aucs)
    return data


def prequential_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("episode_"+k for k in ("original","proxy","linear","native","physical","peak",
                   "trimmed","latest","unscaled","student"))
    data,_,_=physical_evaluation(PREQUENTIAL,frames,arms,y,day,scene,records,"locked_episode_matched",201,
                "episode_",rivals,(("episode_original","episode_proxy"),))
    cols=["episode_matched","episode_original","episode_proxy","episode_linear","episode_physical",
          "episode_peak","episode_trimmed","locked_episode_matched","locked_clipped",
          "dura_locked_episode_matched","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    prior,keys,ids=frozen_frames(RELATION)
    with np.load(PREQUENTIAL/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    training,groups,checks,aucs=[],[],[],[]
    history=[]
    rng=np.random.default_rng(201)
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]
        assert info["history"][:len(history)]==history
        history=info["history"]
        assert sum(t["new_count"] for t in history)==5*(n-6)
        for i,k in enumerate(info["fields"]):
            mu,v=np.array(info["pooled"])[:,i]
            u,w=np.array(info["proxy"])[:,i]
            a,b=info["offset"][i],info["std"][i]
            training.append(dict(n=n,field=k,center=a,scale=b,arrival=mu,variance=v,
                  latest=info["latest"][0][i],proxy=u,proxy_var=w,slope=max(-mu,0.)/(b*v),
                  midpoint=a+.5*b*mu if mu<0 else None,
                  proxy_midpoint=a+.5*b*u if u<0 else None))
        m=table[:,:,arms.index("episode_original")]
        delta=m-prior[n][0][:,:,keys.index("relation_member")]
        z=(m-info["offset"][0])/info["std"][0]
        mu,v=np.array(info["pooled"])[:,0]
        expected=max(-mu,0.)*(z-.5*mu)/v
        error=table[:,:,arms.index("episode_matched")]-expected
        assert abs(error).max()<1.e-9
        checks.append(dict(n=n,count=m.size,member=float(abs(delta).max()),formula=float(abs(error).max()),
                           r200_decision=int(((s[:,arms.index("locked_episode_original")]>=0)!=
                                (prior[n][1][:,keys.index("locked_relation_member")]>=0)).sum())))
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                keep=mask&use
                if not keep.any():
                    continue
                d,inv,count=np.unique(y[keep],return_inverse=True,return_counts=True)
                def avg(q):
                    return float((np.bincount(inv,weights=q)/count).mean())
                current=expected[keep,0]
                raw=m[keep,0]
                groups.append(dict(n=n,subset=tag,role=role,devices=len(d),count=int(keep.sum()),
                 raw=avg(raw),normalized=avg(z[keep,0]),matched=avg(current),
                 original_positive=avg(raw>=0.),positive=avg(current>0.),negative=avg(current<0.),
                 proxy_positive=avg(s[keep,arms.index("episode_proxy")]>0.),
                 cost_before=avg(np.logaddexp(0.,raw if role=="unknown" else -raw)),
                 cost=avg(np.logaddexp(0.,current if role=="unknown" else -current))))
            take=mask&((y>=n)|((y<n)&(p!=y)))
            if not (take&(y<n)).any() or not (take&(y>=n)).any():
                continue
            base=panel_auc(y[take],n,s[take,arms.index("episode_original")])
            for k in cols:
                pair=panel_auc(y[take],n,s[take,arms.index(k)])
                interval=bootstrap(pair-base,rng)
                aucs.append(dict(n=n,subset=tag,arm=k,auc=float(pair.mean()),reference=float(base.mean()),
                             delta=float((pair-base).mean()),lo=interval["lo"],hi=interval["hi"],
                             devices=pair.shape[0],neg=pair.shape[1]))
    data.update(episode_training=training,episode_roles=groups,episode_checks=checks,episode_miss=aucs)
    return data


def association_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("assoc_"+k for k in ("all","paired","native","clock","maximum","pa","time","sig","local"))
    data,_,_=physical_evaluation(ASSOCIATION,frames,arms,y,day,scene,records,"locked_assoc_matched",202,
                "assoc_",rivals,(("assoc_raw","assoc_raw_all"),))
    cols=["assoc_matched","assoc_all","assoc_paired","assoc_native","assoc_clock","assoc_maximum",
          "assoc_raw","assoc_raw_all","assoc_local","locked_assoc_matched","locked_clipped",
          "dura_locked_assoc_matched","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    training,groups,checks=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        info=rec["calibration"]
        assert info["positive"]==5*n*(n-1) and info["negative"]==5*n
        for i,k in enumerate(info["fields"]):
            a,b,v,w=np.array(info["parameters"])[:,i]
            training.append(dict(n=n,field=k,positive=a,negative=b,variance=v,weight=w,
                 extra=info["extra"],standardized=(a-b)/np.sqrt(max(v,1.e-10))))
        raw=table[:,:,arms.index("assoc_raw")]
        full=table[:,:,arms.index("assoc_raw_all")]
        delta=raw[:,0]-table[:,:,arms.index("assoc_local")].mean(1)
        checks0=[]
        for i,k,x in [(0,"assoc_matched",raw),(1,"assoc_all",full)]:
            a,b,v,w=np.array(info["parameters"])[:,i]
            expected=(np.square(x-b)-np.square(x-a))/(2.*max(v,1.e-10)) if a>b else x*0.
            checks0.append(abs(table[:,:,arms.index(k)]-expected).max())
        assert max(checks0)<1.e-8 and abs(delta).max()<1.e-8
        checks.append(dict(n=n,count=raw.size,formula=float(max(checks0)),local=float(abs(delta).max())))
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                keep=mask&use
                d,inv,count=np.unique(y[keep],return_inverse=True,return_counts=True)
                if not len(d):
                    continue
                def avg(q):
                    return float((np.bincount(inv,weights=q)/count).mean())
                t=raw[keep,0]
                a=full[keep,0]
                loc=table[keep,:,arms.index("assoc_local")]
                nominal=loc[np.arange(len(t)),p[keep]]
                groups.append(dict(n=n,subset=tag,role=role,count=len(t),devices=len(d),t=avg(t),
                     variance=avg((t-avg(t))**2),full=avg(a),abs_diff=avg(abs(t-a)),positive=avg(t>0.),
                     nominal=avg(nominal),top=avg(loc.max(1)),named_peak=avg(loc.argmax(1)==p[keep]),
                     true_peak=avg(loc.argmax(1)==y[keep]) if role!="unknown" else None,
                     contribution=avg(s[keep,arms.index("assoc_matched")])))
    data.update(association_training=training,association_roles=groups,association_checks=checks)
    return data


def wrong_name_panel(frames,arms,y,day,columns,seed):
    """Macro AUROC conditional on an already missed known name versus all unknown probes."""
    rng=np.random.default_rng(seed)
    rows=[]
    for n in SIZES:
        _,s,_,p=frames[n]
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            take=mask&((y>=n)|((y<n)&(p!=y)))
            if not (take&(y<n)).any() or not (take&(y>=n)).any():
                continue
            for k in columns:
                pair=panel_auc(y[take],n,s[take,arms.index(k)])
                interval=bootstrap(pair-.5,rng)
                rows.append(dict(n=n,subset=tag,arm=k,auc=float(pair.mean()),
                      lo=interval["lo"]+.5,hi=interval["hi"]+.5,
                      devices=pair.shape[0],neg=pair.shape[1]))
    return rows


def within_clock_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("within_"+k for k in ("paired","between","frequency","precision","frequency_credit",
                  "precision_credit","log_density","equal","sig","pa","time"))
    data,_,_=physical_evaluation(WITHIN_CLOCK,frames,arms,y,day,scene,records,"locked_within_alignment",203,
           "within_",rivals,(("within_raw_frequency","within_raw_precision"),("within_raw","within_raw_equal")))
    cols=["within_alignment","within_frequency","within_precision","within_paired","within_between",
          "within_raw","within_raw_frequency","within_raw_precision","within_raw_equal",
          "locked_within_alignment","locked_clipped","dura_locked_within_alignment","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    prior,previous,ids=frozen_frames(ASSOCIATION)
    with np.load(WITHIN_CLOCK/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    training,groups,checks=[],[],[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]
        assert info["positive"]==5*n*(n-1) and info["negative"]==5*n
        for i,k in enumerate(info["fields"]):
            a,b,v,w=np.array(info["parameters"])[:,i]
            training.append(dict(n=n,field=k,positive=a,negative=b,variance=v,weight=w,
                   standardized=(a-b)/np.sqrt(max(v,1.e-10))))
        raw,freq,precision=[s[:,arms.index("within_"+k)] for k in ("raw","raw_frequency","raw_precision")]
        u=.5*(raw+freq-precision)
        v=.5*(raw+precision-freq)
        points=np.column_stack((raw,freq,precision,u,v))
        a,b,var,w=np.array(info["parameters"])[:,:5]
        expected=(points-.5*(a+b))*np.maximum(a-b,0.)/np.maximum(var,1.e-10)
        diff=s[:,[arms.index("within_"+k) for k in info["fields"][:5]]]-expected
        errors=[abs(table[:,:,arms.index("within_"+new)]-prior[n][0][:,:,previous.index("assoc_"+old)]).max()
                for new,old in (("paired","paired"),("between","all"),("raw_between","raw_all"))]
        assert abs(diff).max()<1.e-8
        checks.append(dict(n=n,count=len(y)*n,formula=float(abs(diff).max()),credit=float(abs(u+v-raw).max()),
                            paired=float(errors[0]),all_shots=float(errors[1]),all_raw=float(errors[2])))
        for tag,mask in [("all",y>=0)]+[(str(t),day==t) for t in np.unique(day)]:
            for role,use in (("hit",p==y),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
                keep=mask&use
                d,inv,count=np.unique(y[keep],return_inverse=True,return_counts=True)
                if not len(d):
                    continue
                def avg(q):
                    return float((np.bincount(inv,weights=q[keep])/count).mean())
                groups.append(dict(n=n,subset=tag,role=role,count=int(keep.sum()),devices=len(d),
                     t=avg(raw),variance=avg((raw-avg(raw))**2),freq=avg(freq),precision=avg(precision),
                     frequency_credit=avg(u),precision_credit=avg(v),interaction=avg(raw-freq-precision),
                     before=avg(s[:,arms.index("within_raw_between")]),
                     after=avg(s[:,arms.index("within_raw_paired")]),positive=avg(raw>0.)))
    data.update(within_training=training,within_roles=groups,within_checks=checks)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2031)
    return data


def boundary_changes(frames,arms,y,methods):
    """Audit all possible names as well as the actual R88 history; the two need not agree."""
    movements=[]
    for pre in ("","dura_"):
        for method in methods:
            arm=pre+method
            j=arms.index(arm)
            previous=None
            for n in SIZES:
                table,s,_,p=frames[n]
                current=table[:,:,j]
                if previous is not None:
                    old=previous.shape[1]
                    step=current[:,:old]-previous
                    added=(previous<0)&(current[:,:old]>=0)
                    lost=(previous>=0)&(current[:,:old]<0)
                    new=(y>=26)&~last&(s[:,j]>=0)
                    movements.append(dict(n=n,arm=arm,comparison=int(step.size),increased=int((step>1.e-10).sum()),
                        max_step=float(step.max()),opened=int(added.sum()),closed=int(lost.sum()),
                        permanent_opened=int(added[y>=26].sum()),permanent_closed=int(lost[y>=26].sum()),
                        proposed_opened=int((added[np.arange(len(y)),np.minimum(p,old-1)]&(p<old)).sum()),
                        unchanged_known=int(((y<n)&(y==p)&(p==last_name)&~last&(s[:,j]>=0)).sum()),
                        fixed_same=int((new&(p==last_name)).sum()),
                        fixed_old=int((new&(p!=last_name)&(p<old)).sum()),
                        fixed_new=int((new&(p>=old)).sum())))
                previous=current
                last=s[:,j]>=0
                last_name=p
    return movements


def protected_cohort_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("protect_"+k for k in ("current","birth","credit","average","diagonal_guard","flat_guard",
                   "pa_guard","equal_guard","positive","negative"))
    data,_,_=physical_evaluation(PROTECTED_COHORT,frames,arms,y,day,scene,records,"locked_protect_guarded",204,
                "protect_",rivals,(("protect_current","protect_equal"),("protect_current","protect_pa")))
    cols=["protect_guarded","protect_current","protect_birth","protect_equal","protect_pa",
          "locked_protect_guarded","locked_protect_current","locked_clipped","dura_locked_protect_guarded",
          "dura_locked_protect_current","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2041)
    prior,keys,ids=frozen_frames(WITHIN_CLOCK)
    with np.load(PROTECTED_COHORT/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    methods=[a for a in arms if a.startswith("locked_protect_")]+["locked_clipped"]
    moves=boundary_changes(frames,arms,y,methods)
    training,checks=[],[]
    parts=[]
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]
        assert info["stages"][:-1]==parts
        parts=info["stages"]
        current=parts[-1]
        assert n==current["n"]
        for i,key in enumerate(info["fields"]):
            w=current["weights"][i]
            a,b,v=[current[k][i] for k in ("positive","negative","scale")]
            training.append(dict(n=n,field=key,positive=a,negative=b,scale=v,weight=w,
                   separation=(a-b)/v,contribution=w*(a-b),condition=current["condition"],
                   shrinkage=current["shrinkage"]))
        old=SIZES[SIZES.index(n)-1] if n>6 else 0
        controls=[float(abs(table[:,:,arms.index("protect_"+new)]-prior[n][0][:,:,keys.index("within_"+previous)]).max())
                  for new,previous in (("equal","alignment"),("pa","pa"))]
        for live,g in [("current","guarded"),("pa","pa_guard"),("equal","equal_guard"),
                         ("diagonal","diagonal_guard"),("flat","flat_guard")]:
            expected=table[:,:,arms.index("protect_"+live)].copy()
            for b in SIZES:
                if b>=n:
                    break
                expected[:,:b]=np.minimum(expected[:,:b],frames[b][0][:,:,arms.index("protect_"+live)])
            diff=abs(expected-table[:,:,arms.index("protect_"+g)]).max()
            checks.append(dict(n=n,guard=g,count=int(expected.size),replay_error=float(diff),equal=controls[0],
                   pa=controls[1],new_max=float(abs(expected[:,old:]-table[:,old:,arms.index("protect_"+live)]).max())))
    data.update(guard_weights=training,guard_checks=checks,boundary_changes=moves)
    return data


def new_name_evidence(frames,arms,y,day,columns,seed):
    """Keep a constant macro weight for each observable device within the given group."""
    rng=np.random.default_rng(seed)
    rows=[]
    for old,n in zip(SIZES,SIZES[1:]):
        _,s,_,p=frames[n]
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for name,unknown in (("unknown",y>=n),("permanent",y>=26)):
                take=mask&(p>=old)&((p==y)|unknown)
                if not (take&(y==p)).any() or not (take&unknown).any():
                    continue
                a,b=np.flatnonzero(take&(p==y)),np.flatnonzero(take&unknown)
                w=np.reciprocal(np.bincount(y[take],minlength=36).clip(1).astype(float))
                W=w[y[a],None]*w[y[b]][None,:]*(p[a,None]==p[b][None,:])
                for k in columns:
                    z=s[:,arms.index(k)]
                    auc=panel_auc(y[take],n,z[take])
                    bounds=bootstrap(auc-.5,rng)
                    dif=z[a,None]-z[b][None,:]
                    same=float((W*((dif>0)+.5*(dif==0))).sum()/W.sum()) if W.sum() else None
                    rows.append(dict(n=n,subset=tag,group=name,arm=k,known=len(a),unknown=len(b),
                         correct=int((z[a]>=0).sum()),false=int((z[b]>=0).sum()),
                         devices=auc.shape[0],negative=auc.shape[1],auc=float(auc.mean()),lower=bounds["lo"]+.5,
                         upper=bounds["hi"]+.5,pairs=int((W>0).sum()),same=same))
    return rows


def birth_witness_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("birthx_"+k for k in ("guarded","local","impact","share","random","latest",
                  "admit","veto","intersection"))
    data,_,_=physical_evaluation(BIRTH_WITNESS,frames,arms,y,day,scene,records,"locked_birthx_conditional",205,
                "birthx_",rivals,(("birthx_residual","birthx_local_only"),("birthx_residual","birthx_share_only")))
    cols=["birthx_conditional","birthx_guarded","birthx_residual","birthx_local_only",
          "birthx_impact_only","birthx_share_only","locked_birthx_conditional","locked_birthx_guarded",
          "locked_clipped","dura_locked_birthx_conditional","dura_locked_birthx_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2051)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2052)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_birthx_")]+["locked_clipped"])
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(BIRTH_WITNESS/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    training,checks=[],[]
    logs=[]
    last=None
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]
        assert info["history"][:len(logs)]==logs
        logs=info["history"]
        if logs:
            t=logs[-1]
            assert t["n"]==n and t["negative_count"]==5*(n-6)
            for i,key in enumerate(info["fields"]):
                pos,neg,all_names=[np.array(t[f])[i] for f in ("positive","negative","all_names")]
                training.append(dict(n=n,field=key,old=t["old"],positive=t["positive_count"],
                   negative=t["negative_count"],separation=t["separation"][i],norm=t["weight_norm"][i],
                   true_selected=float(np.linalg.norm(pos-neg)),true_all=float(np.linalg.norm(pos-all_names))))
        reference=table[:,:,arms.index("birthx_guarded")]
        control=prior[n][0][:,:,keys.index("protect_guarded")]
        extra=table[:,:,arms.index("birthx_residual")]
        error=table[:,:,arms.index("birthx_conditional")]-reference-extra
        fixed=abs(extra[:,:last.shape[1]]-last).max() if last is not None else abs(extra).max()
        checks.append(dict(n=n,count=extra.size,replay=float(abs(reference-control).max()),birth=float(fixed),
                       initial=float(abs(extra[:,:6]).max()),sum_error=float(abs(error).max())))
        last=extra
    data.update(birth_training=training,birth_checks=checks)
    return data


def conditional_birth_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("newlr_"+k for k in ("guarded","permutation","marginal","joint","shared","impact",
                  "residual","share","random","veto","admit"))
    data,_,_=physical_evaluation(CONDITIONAL_BIRTH,frames,arms,y,day,scene,records,"locked_newlr_schur",206,
                "newlr_",rivals,(("newlr_evidence","newlr_marginal_only"),("newlr_evidence","newlr_joint_only")))
    cols=["newlr_evidence","newlr_marginal_only","newlr_joint_only","newlr_shared_only",
          "locked_newlr_schur","locked_newlr_guarded","locked_newlr_permutation","locked_newlr_marginal",
          "dura_locked_newlr_schur","dura_locked_newlr_guarded","dura_locked_newlr_marginal"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2061)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2062)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_newlr_")]+["locked_clipped"])
    comparison,keys,ids=frozen_frames(BIRTH_WITNESS)
    with np.load(CONDITIONAL_BIRTH/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    training,checks=[],[]
    logs=[]
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==comparison[n][2] and np.array_equal(p,comparison[n][3])
        info=rec["calibration"]
        assert info["history"][:len(logs)]==logs
        logs=info["history"]
        if logs:
            t=logs[-1]
            assert t["n"]==n and t["negative"]==5*(n-6)
            for z in t["records"]:
                training.append(dict(n=n,field=z["field"],positive=t["positive"],negative=t["negative"],
                   shrinkage=z["shrinkage"],regression=z["regression"],error=z["error"],
                   conditional=z["separation"][0],marginal=z["separation"][1],
                   joint=z["separation"][2],shared=z["separation"][3],condition=z["condition"]))
        def get(k):
            return table[:,:,arms.index("newlr_"+k)]
        r=get("evidence")
        error=r-get("joint_only")+get("shared_only")
        fixed=abs(r[:,:previous.shape[1]]-previous).max() if previous is not None else abs(r).max()
        checks.append(dict(n=n,count=r.size,conditional=float(abs(error).max()),fixed=float(fixed),
             original=float(abs(get("permutation")-comparison[n][0][:,:,keys.index("birthx_conditional")]).max()),
             guarded=float(abs(get("guarded")-comparison[n][0][:,:,keys.index("birthx_guarded")]).max())))
        previous=r
    data.update(conditional_training=training,conditional_checks=checks)
    return data


def rank_gate_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("qgate_"+k for k in ["guarded","ten","worst","equal","pa","mean","current","soft"])
    data,_,_=physical_evaluation(RANK_GATE,frames,arms,y,day,scene,records,"locked_qgate_birth",207,
                "qgate_",rivals,tuple(map(tuple,[["qgate_mean_ten","qgate_ten"]])))
    cols=["qgate_birth","qgate_guarded","qgate_mean","qgate_equal","qgate_pa","locked_qgate_birth","locked_qgate_guarded","locked_qgate_ten","locked_clipped","dura_locked_qgate_birth","dura_locked_qgate_guarded","dura_locked_qgate_ten","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2071)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2072)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_qgate_")]+["locked_clipped"])
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(RANK_GATE/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    checks,groups,logs=[],[],[]
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        table,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        stages=rec["calibration"]["stages"]
        assert stages[:-1]==logs
        logs=stages
        rank=table[:,:,arms.index("qgate_birth")]
        fixed=float(abs(rank[:,:previous.shape[1]]-previous).max()) if previous is not None else 0.
        bins=next(b for b in SIZES if b==n)
        p2=np.exp(rank[:,-1])*.02
        count=p2*(5*bins+1)-1
        rounded=np.rint(count)
        assert rounded.min()>=0 and rounded.max()<=5*n and abs(count-rounded).max()<1.e-8
        mean=np.exp(table[:,-1,arms.index("qgate_mean")])*.02
        controlled=[]
        for pre in ("","dura_"):
            ref=prior[n][0][:,:,keys.index(pre+"locked_protect_guarded")]
            z=table[:,:,arms.index(pre+"locked_qgate_guarded")]
            a=table[:,:,arms.index(pre+"locked_qgate_birth")]
            controlled.append((float(abs(ref-z).max()),float(abs(np.minimum(ref,rank)-a).max())))
        checks.append(dict(n=n,count=rank.size,original=max(v[0] for v in controlled),
                          cap=max(v[1] for v in controlled),birth=fixed,
                          pooled=float(abs(rounded-count).max()),
                          mean=float(abs((rounded+5.)/(5*n+5.)-mean).max())))
        old=0 if previous is None else previous.shape[1]
        previous=rank
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            for role,use in (("known",y<n),("new",(y<n)&(y>=old)),("hit",y==p),("miss",(y<n)&(y!=p)),
                             ("new_hit",(p>=old)&(p==y)),("unknown",y>=n),("new_unknown",(y>=n)&(p>=old))):
                keep=use&mask
                d,inv,c=np.unique(y[keep],return_inverse=True,return_counts=True)
                if not len(d):
                    continue
                def avg(x):
                    return float((np.bincount(inv,weights=x[keep])/c).mean())
                applied=np.exp(s[:,arms.index("qgate_birth")])*.02
                before=s[:,arms.index("locked_qgate_guarded")]>=0.
                after=s[:,arms.index("locked_qgate_birth")]>=0.
                groups.append(dict(n=n,subset=tag,role=role,devices=len(d),count=int(keep.sum()),
                   mean=avg(p2),tail2=avg(p2<.02),tail10=avg(p2<.1),simple2=avg(mean<.02),
                   actual2=avg(applied<.02),actual10=avg(applied<.1),
                   base=int((before&keep).sum()),veto=int((before&~after&keep).sum())))
    data.update(rank_calibration=groups,rank_checks=checks)
    return data


def chronological_errors(frames,arms,y,day,methods):
    rows=[]
    p=np.stack([frames[n][3] for n in SIZES],axis=1)
    target=y[:,None]
    birth=np.searchsorted(SIZES,y,side="right")
    before=birth[:,None]>np.arange(len(SIZES))
    old=y<6
    foreign=y>=26
    later=(~old)&(~foreign)
    hit=p==target
    for key in methods:
        yes=np.stack([frames[n][1][:,arms.index(key)]>=0 for n in SIZES],axis=1)
        good=yes&hit
        past=(yes&before).any(1)
        success=(good|before).all(1)
        for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
            def count(q):
                return int((mask&q).sum())
            rows.append(dict(arm=key,subset=tag,old=count(old),fixed=count(foreign),new=count(later),
                 initial_known=count(old&yes[:,0]),initial_correct=count(old&good[:,0]),
                 initial_unknown=count(foreign&yes[:,0]),initial_early=count(later&yes[:,0]),
                 ever=count(foreign&yes.any(1)),persistent=count(foreign&yes.all(1)),final=count(foreign&yes[:,-1]),
                 never_before=count(later&~past),stable=count(later&success),
                 eligible=count(later&~past&(hit|before).all(1)),clean=count(later&~past&success),
                 original_late=count(old&good[:,-1]),old_stable=count(old&good.all(1))))
    return rows


def initial_head_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("firsthead_"+k for k in ["guarded","energy","centered","peak","gap","posterior","entropy","agreement","worst","single","soft","veto"])
    data,x,_=physical_evaluation(INITIAL_HEAD,frames,arms,y,day,scene,records,"locked_firsthead_consensus",208,
                "firsthead_",rivals,tuple(map(tuple,[["firsthead_peak","firsthead_energy"]])))
    cols=["firsthead_consensus","firsthead_posterior","firsthead_energy","firsthead_agreement","locked_firsthead_consensus","locked_firsthead_guarded","locked_firsthead_energy","locked_clipped","dura_locked_firsthead_consensus","dura_locked_firsthead_guarded","dura_locked_firsthead_energy","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2081)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2082)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_firsthead_")]+["locked_clipped"])
    from scipy.special import logsumexp
    methods=[a for a in arms if a.startswith(("locked_firsthead_","dura_locked_firsthead_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(INITIAL_HEAD/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    def confidence(z):
        z=z[:,-48:].reshape(-1,8,6)
        return (z-logsumexp(z,axis=2,keepdims=True)).mean(1).max(1)
    with np.load(INITIAL_HEAD/"osr/state-6.npz",allow_pickle=False) as f:
        ref=confidence(f["values"].reshape(30,-1))
    value=confidence(x)
    prob=(1.+(ref[None,:]<=value[:,None]).sum(1))/31.
    checks,groups=[],[]
    for n in SIZES:
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        h=t[:,:,arms.index("firsthead_consensus")]
        assert (h==h[:,:1]).all()
        for pre in ("","dura_"):
            control=prior[n][0][:,:,keys.index(pre+"locked_protect_guarded")]
            normal=t[:,:,arms.index(pre+"locked_firsthead_guarded")]
            main=t[:,:,arms.index(pre+"locked_firsthead_consensus")]
            alt=t[:,:,arms.index(pre+"locked_firsthead_veto")]
            checks.append(dict(n=n,front=pre or "pagr",size=main.size,
                   unchanged=float(abs(main[:,6:]-control[:,6:]).max(initial=0.)),
                   base=float(abs(normal-control).max()),old=float(abs(main[:,:6]-np.minimum(control[:,:6],h[:,:6])).max()),
                   veto=int(((main>=0)!=(alt>=0)).sum()),rank=float(abs(h[:,0]-np.log(prob/.1)).max())))
    for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
        for role,use in (("original",y<6),("later",(y>=6)&(y<26)),("permanent",y>=26)):
            ix=mask&use
            groups.append(dict(subset=tag,role=role,count=int(ix.sum()),average=float(value[ix].mean()),
                 q10=float(np.quantile(value[ix],.1)),median=float(np.median(value[ix])),
                 low=int((prob[ix]<.1).sum()),mean_rank=float(prob[ix].mean())))
    data.update(head_checks=checks,head_groups=groups)
    return data


def old_space_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("oldspace_"+k for k in ["guarded","consensus","span","residual","uncentered","virtual","nearest","nearest_full","coherence","support_ratio","hard"])
    data,x,e=physical_evaluation(OLD_SPACE,frames,arms,y,day,scene,records,"locked_oldspace_ratio",209,
                "oldspace_",rivals,tuple(map(tuple,[["oldspace_span","oldspace_residual"]])))
    cols=["oldspace_ratio","oldspace_residual","oldspace_span","oldspace_consensus","locked_oldspace_ratio","locked_oldspace_guarded","locked_oldspace_consensus","locked_clipped","dura_locked_oldspace_ratio","dura_locked_oldspace_guarded","dura_locked_oldspace_consensus","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2091)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2092)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_oldspace_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_oldspace_","dura_locked_oldspace_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    prior,keys,ids=frozen_frames(INITIAL_HEAD)
    with np.load(OLD_SPACE/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    h=x[:,-160:]
    r=x[:,:160]-h
    checks,groups=[],[]
    for tag,keep in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
        for role,group in (("original",y<6),("later",(y>=6)&(y<26)),("permanent",y>=26)):
            use=group&keep
            z=frames[6][1][use,arms.index("oldspace_ratio")]
            groups.append(dict(subset=tag,role=role,count=int(use.sum()),rank=float(np.exp(z).mean()*.1),
                  low=int((z<0).sum()),projection=float(np.linalg.norm(h[use],axis=1).mean()),
                  residual=float(np.linalg.norm(r[use],axis=1).mean()),coherence=float(np.linalg.norm(x[use,:160],axis=1).mean()),
                  orthogonality=float(np.abs((h[use]*r[use]).sum(1)).max()),
                  reconstruction=float(e[use,-1].max())))
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        for pre in ("","dura_"):
            def difference(key,old):
                return float(abs(t[:,:,arms.index(pre+"locked_oldspace_"+key)]-
                   prior[n][0][:,:,keys.index(pre+"locked_firsthead_"+old)]).max())
            a=t[:,:,arms.index(pre+"locked_oldspace_ratio")]
            g=t[:,:,arms.index(pre+"locked_oldspace_guarded")]
            u=t[:,:,arms.index("oldspace_ratio")]
            checks.append(dict(n=n,front=pre or "pagr",size=a.size,
                unchanged=float(abs(a[:,6:]-g[:,6:]).max(initial=0.)),upper=float((a-g).max()),
                baseline=difference("guarded","guarded"),soft=difference("consensus","soft"),
                hard=difference("head_hard","consensus"),rank=float(abs(u[:,:6]-frames[6][0][:,:,arms.index("oldspace_ratio")]).max()),
                support=rec["calibration"]["reconstruction"]))
    data.update(space_checks=checks,space_groups=groups)
    return data


def support_span_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("sspan_"+k for k in ["guarded","plain","weight","signed","residual","cosine","joint","joint_plain","joint_weight","hard"])
    data,x,e=physical_evaluation(SUPPORT_SPAN,frames,arms,y,day,scene,records,"locked_sspan_corrected",210,
                "sspan_",rivals,tuple(map(tuple,[["sspan_joint","sspan_joint_plain"]])))
    cols=["sspan_corrected","sspan_plain","sspan_joint","sspan_joint_plain","locked_sspan_corrected","locked_sspan_guarded","locked_sspan_plain","locked_clipped","dura_locked_sspan_corrected","dura_locked_sspan_guarded","dura_locked_sspan_plain","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2101)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2102)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_sspan_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_sspan_","dura_locked_sspan_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    prior,keys,ids=frozen_frames(OLD_SPACE)
    with np.load(SUPPORT_SPAN/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    training,checks=[],[]
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]["folds"]
        if previous is None:
            for fold in info:
                for tag in ("one","many"):
                    v=fold[tag]
                    assert abs(v["observed"]-v["correction"]-v["trace"])<1.e-9
                    training.append(dict(slot=fold["slot"],block=tag,**v))
        else:
            assert previous==info
        previous=info
        for pre in ("","dura_"):
            def diff(k,r):
                return float(abs(t[:,:,arms.index(pre+"locked_sspan_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_oldspace_"+r)]).max())
            a=t[:,:,arms.index(pre+"locked_sspan_corrected")]
            g=t[:,:,arms.index(pre+"locked_sspan_guarded")]
            r=t[:,:,arms.index("sspan_corrected")]
            checks.append(dict(n=n,front=pre or "pagr",size=a.size,
                unchanged=float(abs(a[:,6:]-g[:,6:]).max(initial=0.)),upper=float((a-g).max()),
                baseline=diff("guarded","guarded"),plain=diff("plain","support_ratio"),
                rank=float(abs(r[:,:6]-frames[6][0][:,:,arms.index("sspan_corrected")]).max())))
    data.update(span_checks=checks,span_geometry=training)
    return data


def cross_view_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("crossview_"+k for k in ["guarded","confidence","self","product","mixture","gain","pair","full","conditional","permuted","normal"])
    data,x,e=physical_evaluation(CROSS_VIEW,frames,arms,y,day,scene,records,"locked_crossview_transfer",211,
                "crossview_",rivals,tuple(map(tuple,[["crossview_gain","crossview_self"]])))
    cols=["crossview_transfer","crossview_self","crossview_confidence","crossview_pair","locked_crossview_transfer","locked_crossview_guarded","locked_crossview_confidence","locked_clipped","dura_locked_crossview_transfer","dura_locked_crossview_guarded","dura_locked_crossview_confidence","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2111)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2112)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_crossview_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_crossview_","dura_locked_crossview_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    prior,keys,ids=frozen_frames(SUPPORT_SPAN)
    with np.load(CROSS_VIEW/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(f["ids"],ids)
    checks=[]
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        for pre in ("","dura_"):
            a=t[:,:,arms.index(pre+"locked_crossview_transfer")]
            g=t[:,:,arms.index(pre+"locked_crossview_guarded")]
            r=t[:,:,arms.index("crossview_transfer")]
            checks.append(dict(n=n,front=pre or "pagr",size=a.size,
                unchanged=float(abs(a[:,6:]-g[:,6:]).max(initial=0.)),upper=float((a-g).max()),
                baseline=float(abs(g-prior[n][0][:,:,keys.index(pre+"locked_sspan_guarded")]).max()),
                rank=float(abs(r[:,:6]-frames[6][0][:,:,arms.index("crossview_transfer")]).max())))
    data["initial_checks"]=checks
    geometry,groups=[],[]
    base=records[0]["calibration"]
    for rec in records:
        assert rec["calibration"]["folds"]==base["folds"]
    for j,k in enumerate(("embedding","fft","time","frequency","pa","sig")):
        geometry.append(dict(field=k,dimension=float(np.mean([t["dim"][j] for t in base["folds"]])),
                     scale=float(np.mean([t["scale"][j] for t in base["folds"]]))))
    for tag,mask in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
        for name,role in (("original",y<6),("later",(y>=6)&(y<26)),("permanent",y>=26)):
            keep=mask&role
            for k in ("transfer","product","confidence","self","gain","conditional","permuted"):
                a=frames[6][1][keep,arms.index("crossview_"+k)]
                groups.append(dict(subset=tag,role=name,field=k,count=len(a),low=int((a<0).sum()),
                    rank=float(np.exp(a).mean()*.1)))
    data.update(view_geometry=geometry,view_groups=groups)
    return data


def deletion_likelihood_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("delete_"+k for k in ["guarded","absolute","relative","named","peak","mean","latest","survival","veto","admit"])
    data,x,e=physical_evaluation(DELETION_LIKELIHOOD,frames,arms,y,day,scene,records,"locked_delete_mixture",212,
                "delete_",rivals,tuple(map(tuple,[["delete_raw","delete_raw_abs"],["delete_raw","delete_raw_rel"],["delete_raw","delete_raw_named"]])))
    cols=["delete_raw","delete_raw_abs","delete_raw_rel","delete_raw_named","locked_delete_mixture","locked_delete_guarded","locked_delete_absolute","locked_clipped","dura_locked_delete_mixture","dura_locked_delete_guarded","dura_locked_delete_absolute","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2121)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2122)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_delete_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_delete_","dura_locked_delete_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    from scipy.special import logsumexp
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(DELETION_LIKELIHOOD/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,logs,training,groups=[],[],[],[]
    old=0
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        info=rec["calibration"]["omissions"]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3]) and info[:-1]==logs
        logs=info
        q=info[-1]
        assert q["positive"]==5*n*(n-1) and q["negative"]==5*n
        d=np.array(q["covariance"])
        training.append(dict(n=n,known_A=q["known"][0],known_C=q["known"][1],
                       unknown_A=q["unknown"][0],unknown_C=q["unknown"][1],wa=q["weights"][0][0],
                       wc=q["weights"][1][0],correlation=d[0,1]/np.sqrt(d[0,0]*d[1,1]),
                       joint=q["separation"][0],absolute=q["separation"][1],relative=q["separation"][2]))
        def field(k):
            return t[:,:,arms.index("delete_"+k)]
        r=field("raw")
        latest=field("plain")[:,0]
        frozen=abs(r[:,:old]-previous).max() if old else 0.
        # Assemble previously registered names with this stage's score applied to each hypothesis.
        err=abs(r[:,old:]-latest[:,None]).max()
        assert abs(field("mixture")-field("guarded")-r).max()<1.e-9
        controls=[]
        for pre in ("","dura_"):
            controls.append(float(abs(t[:,:,arms.index(pre+"locked_delete_guarded")]-
                                      prior[n][0][:,:,keys.index(pre+"locked_protect_guarded")]).max()))
        checks.append(dict(n=n,count=r.size,previous=float(frozen),birth=float(err),control=max(controls),
                       initial=float(abs(logsumexp(field("raw_named"),axis=1)-np.log(n)-latest).max()) if not old else None))
        for role,use in (("hit",y==p),("miss",(y<n)&(p!=y)),("unknown",y>=n)):
            groups.append(dict(n=n,role=role,count=int(use.sum()),current=float(latest[use].mean()),
                       frozen=float(s[use,arms.index("delete_raw")].mean()),abs_score=float(s[use,arms.index("delete_raw_abs")].mean()),
                       rel_score=float(s[use,arms.index("delete_raw_rel")].mean()),
                       added=float((s[use,arms.index("delete_raw")]>0.).mean())))
        previous=r
        old=n
    data.update(omission_training=training,omission_checks=checks,omission_roles=groups)
    return data


def conditional_errors(frames,arms,y,day,methods,baseline):
    """Keep the original packet weighting for partitions of a balanced panel."""
    data=[]
    for n in SIZES:
        _,s,_,p=frames[n]
        for pre in ("","dura_"):
            before=s[:,arms.index(pre+baseline)]>=0
            hit=y==p
            known=y<n
            for tag,keep in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
                for key in methods:
                    a=s[:,arms.index(pre+key)]
                    for role,positive,negative in (
                         ("opposite",hit&~before,~known&before),("rescue",hit&~before,~known&~before),
                         ("protect",hit&before,~known&before),("miss",known&~hit&~before,~known&before)):
                        u,v=a[keep&positive],np.sort(a[keep&negative])
                        if not min(len(u),len(v)):
                            continue
                        score=.5*(np.searchsorted(v,u)+np.searchsorted(v,u,side="right")).mean()/len(v)
                        data.append(dict(n=n,subset=tag,arm=pre+key,role=role,known=len(u),unknown=len(v),auc=float(score),
                                pos_penalty=int((u<0).sum()),neg_penalty=int((v<0).sum()),pos_bonus=int((u>0).sum()),
                                neg_bonus=int((v>0).sum()),known_score=float(u.mean()),foreign_score=float(v.mean())))
    return data


def arrival_errors_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("exposure_"+k for k in ["guarded","pooled","accepted","rejected","average","recent","live","veto","admit","old_guard"])
    data,x,e=physical_evaluation(ARRIVAL_ERRORS,frames,arms,y,day,scene,records,"locked_exposure_robust",213,
                "exposure_",rivals,tuple(map(tuple,[["exposure_raw","exposure_raw_pool"],["exposure_raw_accept","exposure_raw_reject"]])),distinct=True)
    cols=["exposure_raw","exposure_raw_pool","exposure_raw_accept","exposure_raw_reject","locked_exposure_robust","locked_exposure_guarded","locked_exposure_pooled","locked_clipped","dura_locked_exposure_robust","dura_locked_exposure_guarded","dura_locked_exposure_pooled","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2131)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2132)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_exposure_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_exposure_","dura_locked_exposure_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    raw=["exposure_"+name for name in ("raw","raw_pool","raw_accept","raw_reject")]
    data["opposing"]=conditional_errors(frames,arms,y,day,raw,"locked_exposure_guarded")
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(ARRIVAL_ERRORS/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    history,checks=[],[]
    for pre,path in (("",""),("dura_","dura-")):
        previous=None
        logs=[]
        for n,row in zip(SIZES,records,strict=True):
            t,s,names,p=frames[n]
            assert names==prior[n][2] and np.array_equal(p,prior[n][3])
            src=row if not pre else row["historical"]
            info=src["calibration"]["history"]
            assert info[:len(logs)]==logs
            logs=info
            with np.load(ARRIVAL_ERRORS/f"osr/{path}state-{n}.npz",allow_pickle=False) as f:
                assert str(f["space"])==src["space"] and len(f["picks"])==5*(n-6)
                a=f["exposure"]
                assert np.isfinite(a).all() and len(a)==5*(n-6)
            if logs:
                q=logs[-1]
                incoming=a[-q["count"]:]
                assert q["hits"]==int((a>=0).sum()) and q["admitted"]==int((incoming>=0).sum())
                history.append(dict(n=n,old=q["old"],front=pre or "pagr",observations=len(incoming),
                   count=q["admitted"],exposures=len(a),admitted=q["hits"],mean=float(incoming.mean()),
                   pooled=q["groups"][0]["separation"],hard=q["groups"][1]["separation"],
                   easy=q["groups"][2]["separation"],seconds=src["replay_s"],state=src["incremental_state_bytes"]))
            def col(k):
                return t[:,:,arms.index(pre+"exposure_"+k)]
            a,b=col("raw_accept"),col("raw_reject")
            expected=np.where(a*b>0.,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
            actual=col("raw")
            fixed=abs(actual[:,:previous.shape[1]]-previous).max() if previous is not None else abs(actual).max()
            pool=col("raw_pool")
            checks.append(dict(n=n,front=pre or "pagr",size=actual.size,history=float(fixed),
             sign=float(abs(expected-actual).max()),pooled=float(abs(pool-t[:,:,arms.index("exposure_raw_pool")]).max()),
             earlier=float(abs(t[:,:,arms.index(pre+"locked_exposure_guarded")]-prior[n][0][:,:,keys.index(pre+"locked_protect_guarded")]).max())))
            previous=actual
    data.update(arrival_checks=checks,arrival_statistics=history)
    return data


def matched_selection_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("matchedsel_"+k for k in ["guarded","privileged","marginal","joint","shared","full_choice","veto","admit","protected"])
    data,x,e=physical_evaluation(MATCHED_SELECTION,frames,arms,y,day,scene,records,"locked_matchedsel_conditioned",214,
                "matchedsel_",rivals,tuple(map(tuple,[["matchedsel_raw","matchedsel_raw_privileged"],["matchedsel_raw","matchedsel_raw_marginal"],["matchedsel_raw","matchedsel_raw_shared"]])))
    cols=["matchedsel_raw","matchedsel_raw_privileged","matchedsel_raw_marginal","matchedsel_raw_shared","locked_matchedsel_conditioned","locked_matchedsel_guarded","locked_matchedsel_privileged","locked_clipped","dura_locked_matchedsel_conditioned","dura_locked_matchedsel_guarded","dura_locked_matchedsel_privileged","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2141)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2142)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_matchedsel_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_matchedsel_","dura_locked_matchedsel_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["matchedsel_"+k for k in ("raw","raw_privileged","raw_marginal","raw_joint","raw_shared")],"locked_matchedsel_guarded")
    prior,keys,ids=frozen_frames(PROTECTED_COHORT)
    with np.load(MATCHED_SELECTION/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,trial=[],[],[]
    last=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        logs=rec["calibration"]["history"]
        assert logs[:len(history)]==history
        history=logs
        if logs:
            current=logs[-1]
            for i,key in enumerate(("conditioned","marginal","joint","shared","privileged","full_choice")):
                ref,index=("matched",i) if i<4 else (("privileged","full")[i-4],0)
                pre=current["before"]
                trial.append(dict(n=n,old=current["old"],method=key,separation=current[ref]["separation"][index],
                            selection=current["selection"],known=pre["known"][i] if pre else None,
                            incoming=pre["foreign"][i] if pre else None))
        def col(k):
            return t[:,:,arms.index("matchedsel_"+k)]
        r=col("raw")
        diff=r+col("raw_shared")-col("raw_joint")
        fixed=abs(r[:,:last.shape[1]]-last).max() if last is not None else abs(r).max()
        controls=[abs(t[:,:,arms.index(pre+"locked_matchedsel_guarded")]-
                      prior[n][0][:,:,keys.index(pre+"locked_protect_guarded")]).max() for pre in ("","dura_")]
        checks.append(dict(n=n,count=r.size,conditional=float(abs(diff).max()),fixed=float(fixed),
                           guarded=float(max(controls)),early=float(abs(r[:,:6]).max())))
        last=r
    data.update(matched_checks=checks,matched_training=trial)
    return data


def joint_history_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("history_"+k for k in ["split","guarded","birth","live","now","at_birth","guard_live","marginal","negative","positive","shared","joint","privileged"])
    data,x,e=physical_evaluation(JOINT_HISTORY,frames,arms,y,day,scene,records,"locked_history_paired",215,
                "history_",rivals,tuple(map(tuple,[["history_paired","history_now"],["history_guarded","history_now"],["history_last_guard","history_last_condition"]])))
    cols=["history_paired","history_guarded","history_last_guard","history_last_condition","locked_history_paired","locked_history_split","locked_history_guarded","locked_clipped","dura_locked_history_paired","dura_locked_history_split","dura_locked_history_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2151)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2152)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_history_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_history_","dura_locked_history_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["history_"+k for k in ("paired","guarded","split","last_condition","now")],"locked_history_guarded")
    prior,keys,ids=frozen_frames(MATCHED_SELECTION)
    with np.load(JOINT_HISTORY/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,transitions=[],[]
    for pre in ("","dura_"):
        last=None
        for n in SIZES:
            t,s,names,p=frames[n]
            assert names==prior[n][2] and np.array_equal(p,prior[n][3])
            def at(k):
                return t[:,:,arms.index(pre+"locked_history_"+k)]
            delta=max(abs(at(cur)-prior[n][0][:,:,keys.index(pre+"locked_matchedsel_"+then)]).max()
                      for cur,then in (("split","protected"),("guarded","guarded"),("birth","conditioned"),("live","latest")))
            low,current,instant=at("split"),at("paired"),at("now")
            upper=instant.copy()
            if last is not None:
                upper[:,:last.shape[1]]=np.minimum(last,upper[:,:last.shape[1]])
            last=upper.copy()
            a=current-low
            b=upper-current
            checks.append(dict(n=n,side=pre or "pagr",count=a.size,controls=float(delta),
                          lower_violation=int((a< -1.e-10).sum()),upper_violation=int((b< -1.e-10).sum()),
                          lower_gap=int((a>1.e-10).sum()),upper_gap=int((b>1.e-10).sum()),
                          lower_mean=float(a.mean()),upper_mean=float(b.mean())))
            for label,left,right in (("split_to_paired",low,current),("paired_to_bound",current,upper),
                                     ("bound_to_now",upper,instant)):
                idx=(np.arange(len(y)),p)
                l,h=left[idx],right[idx]
                for tag,keep in [("all",y>=0)]+[(str(v),day==v) for v in np.unique(day)]:
                    for role,r in (("hit",p==y),("wrong",(y<n)&(p!=y)),("unknown",y>=n),("fixed",y>=26)):
                        use=keep&r
                        transitions.append(dict(n=n,side=pre or "pagr",subset=tag,role=role,interval=label,
                              total=int(use.sum()),gap=int((use&(h-l>1.e-10)).sum()),
                              unlocked=int((use&(l<0)&(h>=0)).sum()),lost=int((use&(l>=0)&(h<0)).sum())))
    data.update(joint_proof=checks,component_price=transitions)
    return data


def entry_cohort_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("entry_"+k for k in ["paired","guarded","new","change","uniform","individual","mean","veto","admit","with_guard"])
    data,x,e=physical_evaluation(ENTRY_COHORT,frames,arms,y,day,scene,records,"locked_entry_conditional",216,
                "entry_",rivals,tuple(map(tuple,[["entry_raw","entry_raw_new"],["entry_raw","entry_raw_change"],["entry_raw","entry_raw_omit"],["entry_raw","entry_raw_gain"]])))
    cols=["entry_raw","entry_raw_new","entry_raw_change","entry_raw_omit","entry_raw_gain","locked_entry_conditional","locked_entry_paired","locked_entry_guarded","locked_clipped","dura_locked_entry_conditional","dura_locked_entry_paired","dura_locked_entry_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2161)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2162)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_entry_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_entry_","dura_locked_entry_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["entry_"+k for k in ("raw","raw_new","raw_change","raw_omit","raw_gain")],"locked_entry_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(ENTRY_COHORT/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,training,history=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]["entry"]
        assert info[:len(history)]==history
        history=info
        if info:
            h=info[-1]
            prior_trial=h["previous"]
            for i,field in enumerate(("conditional","new","change","uniform")):
                training.append(dict(n=n,method=field,support=h["support"],shrinkage=h["shrinkage"],
                             old_gap=float(max(map(abs,h["paired_gap"][:5]))),separation=h["separation"][i],
                             present=prior_trial["present"][i] if prior_trial else None,
                             absent=prior_trial["absent"][i] if prior_trial else None,
                             win=prior_trial["win"][i] if prior_trial else None))
        def col(k):
            return t[:,:,arms.index("entry_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else abs(a).max()
        error=max(abs(t[:,:,arms.index(pre+"locked_entry_"+k)]-
                      prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                      for pre in ("","dura_") for k in ("paired","guarded"))
        delta=a-col("raw_omit")
        conserve=max([float(abs(delta[:,b:v].mean(1)).max()) for b,v in zip(SIZES,SIZES[1:]) if v<=n]+[0.])
        checks.append(dict(n=n,count=a.size,controls=float(error),initial=float(abs(a[:,:6]).max()),
                           fixed=float(drift),conservation=conserve,identity=float(abs(delta-col("raw_gain")).max())))
        past=a
    data.update(entry_checks=checks,entry_training=training)
    return data


def paired_revision_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("revision_"+k for k in ["paired","now","uncertain","independent","unanimous","weakest","median","guard_variance","conditional_variance","direct"])
    data,x,e=physical_evaluation(PAIRED_REVISION,frames,arms,y,day,scene,records,"locked_revision_stable",217,
                "revision_",rivals,tuple(map(tuple,[["revision_gap","revision_released"],["revision_gap","revision_debt"]])))
    cols=["revision_stable","revision_gap","revision_released","revision_debt","locked_revision_stable","locked_revision_paired","locked_revision_now","locked_clipped","dura_locked_revision_stable","dura_locked_revision_paired","dura_locked_revision_now","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2171)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2172)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_revision_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_revision_","dura_locked_revision_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["revision_"+k for k in ("stable","now","gap","released","debt")],"locked_revision_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(PAIRED_REVISION/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    proof=[]
    old=0
    for n in SIZES:
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        def col(k):
            return t[:,:,arms.index("revision_"+k)]
        comparison=max(abs(t[:,:,arms.index(pre+"locked_revision_"+k)]-
                       prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                       for pre in ("","dura_") for k in ("paired","now","guarded","split"))
        z=np.stack([col(k) for k in ["stable","paired","now","uncertain","independent","unanimous","weakest","median","guard_variance","conditional_variance","direct"]])
        proof.append(dict(n=n,count=z.shape[1]*n,controls=float(comparison),
                         lower=int((z<col("paired")-1.e-10).sum()),upper=int((z>col("now")+1.e-10).sum()),
                         initial=float(abs(z[:,:,old:]-col("paired")[:,old:]).max()),
                         residual=float(abs(col("gap")-col("released")-col("debt")).max())))
        old=n
    data["revision_checks"]=proof
    cases=[]
    for pre in ("","dura_"):
        for variant in ["stable","paired","now","uncertain","independent","unanimous","weakest","median","guard_variance","conditional_variance","direct"]:
            arm=pre+"locked_revision_"+variant
            j=arms.index(arm)
            k=arms.index(pre+"locked_revision_paired")
            for step,n in enumerate(SIZES):
                t,s,names,p=frames[n]
                now=s[:,j]>=0
                gain=now&(s[:,k]<0)
                lost=~now&(s[:,k]>=0)
                same=np.zeros_like(now)
                same_unknown=np.zeros_like(now)
                prior_veto=np.zeros_like(now)
                for b in SIZES[:step]:
                    _,old,_,previous=frames[b]
                    confirmed=(previous==p)&(old[:,j]<0)
                    same|=confirmed
                    same_unknown|=confirmed&(y>=b)
                    prior_veto|=(previous==p)&(old[:,k]<0)
                for role,r in (("hit",y==p),("wrong",(y<n)&(y!=p)),("unknown",y>=n),("fixed",y>=26)):
                    cases.append(dict(n=n,arm=arm,role=role,total=int(r.sum()),gained=int((r&gain).sum()),
                                lost=int((r&lost).sum()),old_block=int((r&prior_veto).sum()),
                                freed_block=int((r&prior_veto&gain).sum()),reopened=int((r&same&now).sum()),
                                reopened_from_unknown=int((r&same_unknown&now).sum())))
    data["revision_decisions"]=cases
    return data


def spherical_identity_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("sphere_"+k for k in ["paired","guarded","gaussian","cosine","uniform","peak","named","current","veto","admit","uncalibrated"])
    data,x,e=physical_evaluation(SPHERICAL_IDENTITY,frames,arms,y,day,scene,records,"locked_sphere_mixture",218,
                "sphere_",rivals,tuple(map(tuple,[["sphere_raw","sphere_raw_gaussian"],["sphere_raw","sphere_raw_cosine"],["sphere_raw","sphere_raw_named"]])))
    cols=["sphere_raw","sphere_raw_gaussian","sphere_raw_cosine","sphere_raw_named","locked_sphere_mixture","locked_sphere_paired","locked_sphere_guarded","locked_clipped","dura_locked_sphere_mixture","dura_locked_sphere_paired","dura_locked_sphere_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2181)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2182)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_sphere_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_sphere_","dura_locked_sphere_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["sphere_"+k for k in ("raw","raw_gaussian","raw_cosine","raw_named")],"locked_sphere_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(SPHERICAL_IDENTITY/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,training,parameters,history=[],[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]["sphere"]
        assert info[:len(history)]==history
        history=info
        h=info[-1]
        for i,meth in enumerate(("mixture","gaussian","cosine","uniform","peak")):
            a,b,v=(h[k][i] for k in ("positive","negative","variance"))
            training.append(dict(n=n,method=meth,positive=a,negative=b,variance=v,separation=(a-b)**2/max(v,1.e-8)))
        for i,field in enumerate(("fft","time","frequency","pa","sig")):
            parameters.append(dict(n=n,view=field,**{k:h[k][i] for k in ("dimension","same","different","within","between")}))
        a=t[:,:,arms.index("sphere_raw")]
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        error=max(abs(t[:,:,arms.index(pre+"locked_sphere_"+k)]-
                      prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                      for pre in ("","dura_") for k in ("paired","guarded"))
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
    data.update(sphere_checks=checks,sphere_training=training,sphere_parameters=parameters)
    return data


def tangent_identity_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("tangent_"+k for k in ["original","paired","centered","whitened","gaussian","cosine","peak","veto","admit","now","named"])
    data,x,e=physical_evaluation(TANGENT_IDENTITY,frames,arms,y,day,scene,records,"locked_tangent_tangent",219,
                "tangent_",rivals,tuple(map(tuple,[["tangent_raw","tangent_raw_original"],["tangent_raw","tangent_raw_centered"],["tangent_raw","tangent_raw_whitened"]])))
    cols=["tangent_raw","tangent_raw_original","tangent_raw_centered","tangent_raw_whitened","locked_tangent_tangent","locked_tangent_original","locked_tangent_paired","locked_clipped","dura_locked_tangent_tangent","dura_locked_tangent_original","dura_locked_tangent_paired","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2191)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2192)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_tangent_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_tangent_","dura_locked_tangent_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["tangent_"+k for k in ("raw","raw_original","raw_centered","raw_whitened")],"locked_tangent_paired")
    prior,keys,ids=frozen_frames(SPHERICAL_IDENTITY)
    with np.load(TANGENT_IDENTITY/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,training,parameters,history=[],[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        info=rec["calibration"]["tangent"]
        assert info[:len(history)]==history
        history=info
        h=info[-1]
        for i,meth in enumerate(("tangent","original","centered","whitened","gaussian","cosine","peak")):
            a,b,v=(h[k][i] for k in ("positive","negative","variance"))
            training.append(dict(n=n,method=meth,positive=a,negative=b,variance=v,separation=(a-b)**2/max(v,1.e-8)))
        for field,row in zip(("fft","time","frequency","pa","sig"),h["views"],strict=True):
            for transform,(d,u,v) in zip(("tangent","original","centered","whitened"),row,strict=True):
                parameters.append(dict(n=n,view=field,transform=transform,dimension=d,same=u,different=v))
        a=t[:,:,arms.index("tangent_raw")]
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        error=max(abs(t[:,:,arms.index(pre+"locked_tangent_"+k)]-
                      prior[n][0][:,:,keys.index(pre+"locked_sphere_"+z)]).max()
                      for pre in ("","dura_") for k,z in (("paired","paired"),("original","mixture")))
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
    data.update(tangent_checks=checks,tangent_training=training,tangent_parameters=parameters)
    return data


def conditional_alignment_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("withinpair_"+k for k in ["paired","guarded","unadjusted","marginal","marginal_full","veto","admit","latest","protected","with_guard"])
    data,x,e=physical_evaluation(CONDITIONAL_ALIGNMENT,frames,arms,y,day,scene,records,"locked_withinpair_residual",221,
                "withinpair_",rivals,tuple(map(tuple,[["withinpair_raw","withinpair_raw_full"],["withinpair_raw","withinpair_raw_marginal"],["withinpair_raw","withinpair_raw_plain"],["withinpair_raw","withinpair_raw_shared"]])))
    cols=["withinpair_raw","withinpair_raw_full","withinpair_raw_marginal","withinpair_raw_plain","withinpair_raw_shared","locked_withinpair_residual","locked_withinpair_paired","locked_withinpair_guarded","locked_clipped","dura_locked_withinpair_residual","dura_locked_withinpair_paired","dura_locked_withinpair_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2211)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2212)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_withinpair_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_withinpair_","dura_locked_withinpair_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["withinpair_"+k for k in ["raw","raw_full","raw_marginal","raw_plain","raw_shared"]],"locked_withinpair_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(CONDITIONAL_ALIGNMENT/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_withinpair_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded"))
        def col(k):
            return t[:,:,arms.index("withinpair_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["alignment"]
        assert h[:len(history)]==history
        history=h
        row=h[-1]
        for j,k in enumerate(("residual","full","marginal","plain","shared")):
            stats.append(dict(n=n,method=k,separation=row["separation"][j],lambda_diag=row["shrinkage"],
                              cross_norm=row["cross_norm"],correlation=row["correlation"]))
    data.update(withinpair_checks=checks,withinpair_training=stats)
    return data


def orbit_radius_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("radius_"+k for k in ["paired","guarded","mean","ripple","joint","named","peak","veto","admit","now","first_stage"])
    data,x,e=physical_evaluation(ORBIT_RADIUS,frames,arms,y,day,scene,records,"locked_radius_initial",222,
                "radius_",rivals,tuple(map(tuple,[["radius_raw","radius_raw_mean"],["radius_raw","radius_raw_ripple"],["radius_raw","radius_raw_named"]])))
    cols=["radius_raw","radius_raw_mean","radius_raw_ripple","radius_raw_named","locked_radius_initial","locked_radius_paired","locked_radius_guarded","locked_clipped","dura_locked_radius_initial","dura_locked_radius_paired","dura_locked_radius_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2221)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2222)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_radius_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_radius_","dura_locked_radius_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["radius_"+k for k in ["raw","raw_mean","raw_ripple","raw_named"]],"locked_radius_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(ORBIT_RADIUS/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_radius_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded"))
        def col(k):
            return t[:,:,arms.index("radius_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["radius"]
        assert h[:len(history)]==history
        history=h
        head=h[-1]
        for j in range(35):
            stats.append(dict(n=n,view=("identity","time","frequency","pa","sig0","sig1","sig2")[j%7],
                       harmonic=j//7,sd=head["sd"][j],shrinkage=head["shrinkage"][j]))
        mask=slice(6,n)
        checks[-1]["new_error"]=float(abs(col("initial")[:,mask]-col("paired")[:,mask]).max()) if n>6 else 0.
    data.update(radius_checks=checks,radius_training=stats)
    return data


def set_logistic_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("setlog_"+k for k in ["paired","guarded","binary","plain","cold","peak","selected","veto","admit","current","initial"])
    data,x,e=physical_evaluation(SET_LOGISTIC,frames,arms,y,day,scene,records,"locked_setlog_set",223,
                "setlog_",rivals,tuple(map(tuple,[["setlog_raw","setlog_raw_binary"],["setlog_raw","setlog_raw_plain"],["setlog_raw","setlog_raw_selected"]])))
    cols=["setlog_raw","setlog_raw_binary","setlog_raw_plain","setlog_raw_selected","locked_setlog_set","locked_setlog_paired","locked_setlog_guarded","locked_clipped","dura_locked_setlog_set","dura_locked_setlog_paired","dura_locked_setlog_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2231)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2232)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_setlog_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_setlog_","dura_locked_setlog_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["setlog_"+k for k in ["raw","raw_binary","raw_plain","raw_selected"]],"locked_setlog_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(SET_LOGISTIC/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_setlog_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded"))
        def col(k):
            return t[:,:,arms.index("setlog_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["objectives"]
        assert h[:len(history)]==history
        history=h
        for mode,q in zip(("binary","set","plain","cold"),h[-1]["training"],strict=True):
            w=np.asarray(q["weights"])
            stats.append(dict(n=n,mode=mode,binary=q["loss"][0],set=q["loss"][1],
                     penalty=q["objective"],iterations=q["iterations"],norm=q["scale"],bias=q["bias"],
                     direction=float(np.linalg.norm(w[:8])),spread=float(np.linalg.norm(w[8:16])),
                     frequency=float(np.linalg.norm(w[16:]))))
    data.update(setlog_checks=checks,setlog_training=stats)
    return data


def projected_roster_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("projectedset_"+k for k in ["paired","guarded","binary","set_base","binary_base","named","peak","veto","admit","latest","initial"])
    data,x,e=physical_evaluation(PROJECTED_ROSTER,frames,arms,y,day,scene,records,"locked_projectedset_direction",224,
                "projectedset_",rivals,tuple(map(tuple,[["projectedset_raw","projectedset_raw_binary"],["projectedset_raw","projectedset_raw_base"],["projectedset_raw","projectedset_raw_selected"]])))
    cols=["projectedset_raw","projectedset_raw_binary","projectedset_raw_base","projectedset_raw_selected","locked_projectedset_direction","locked_projectedset_paired","locked_projectedset_guarded","locked_clipped","dura_locked_projectedset_direction","dura_locked_projectedset_paired","dura_locked_projectedset_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2241)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2242)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_projectedset_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_projectedset_","dura_locked_projectedset_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["projectedset_"+k for k in ["raw","raw_binary","raw_base","raw_selected"]],"locked_projectedset_paired")
    prior,keys,ids=frozen_frames(SET_LOGISTIC)
    with np.load(PROJECTED_ROSTER/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_projectedset_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_setlog_"+z)]).max()
                  for pre in ("","dura_") for k,z in (("paired","paired"),("guarded","guarded"),("set_base","set"),("binary_base","binary")))
        def col(k):
            return t[:,:,arms.index("projectedset_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        entries=rec["calibration"]["projected"]
        assert entries[:len(history)]==history
        history=entries
        stats.extend(entries[-2:])
    data.update(projectedset_checks=checks,projectedset_training=stats)
    return data


def impostor_precision_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("ipr_"+k for k in ["paired","guarded","diagonal","offset","offset_diag","binary","base","named","current","veto","admit"])
    data,x,e=physical_evaluation(IMPOSTOR_PRECISION,frames,arms,y,day,scene,records,"locked_ipr_conditional",225,
                "ipr_",rivals,tuple(map(tuple,[["ipr_raw","ipr_raw_diagonal"],["ipr_raw","ipr_raw_offset"],["ipr_raw","ipr_raw_binary"]])))
    cols=["ipr_raw","ipr_raw_diagonal","ipr_raw_offset","ipr_raw_binary","locked_ipr_conditional","locked_ipr_paired","locked_ipr_guarded","locked_clipped","dura_locked_ipr_conditional","dura_locked_ipr_paired","dura_locked_ipr_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2251)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2252)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_ipr_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_ipr_","dura_locked_ipr_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["ipr_"+k for k in ["raw","raw_diagonal","raw_offset","raw_binary"]],"locked_ipr_paired")
    prior,keys,ids=frozen_frames(SET_LOGISTIC)
    with np.load(IMPOSTOR_PRECISION/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_ipr_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_setlog_"+z)]).max()
                  for pre in ("","dura_") for k,z in (("paired","paired"),("guarded","guarded"),("base","set")))
        def col(k):
            return t[:,:,arms.index("ipr_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["impostor"]
        assert h[:len(history)]==history
        history=h
        row=h[-1]
        for i,k in enumerate(("conditional","diagonal","offset","offset_diag","binary","base")):
            fit=row["pooled" if i<4 else "binary"]
            forecast=row["previous"]
            stats.append(dict(n=n,method=k,delta=fit["shift"][i%4] if i<5 else None,
                 rms=fit["rms"] if i<5 else None,bias_range=fit["range"] if i<5 else None,
                 batch=forecast["n"] if forecast else None,mean=forecast["mean"][i] if forecast else None,
                 positive=forecast["positive"][i] if forecast else None))
    data.update(ipr_checks=checks,ipr_training=stats)
    return data


def roster_signature_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("pattern_"+k for k in ["paired","guarded","sparse","level","sparse_level","diagonal","sparse_diagonal","isotropic","named","veto","current"])
    data,x,e=physical_evaluation(ROSTER_SIGNATURE,frames,arms,y,day,scene,records,"locked_pattern_pattern",226,
                "pattern_",rivals,tuple(map(tuple,[["pattern_raw","pattern_raw_sparse"],["pattern_raw","pattern_raw_level"],["pattern_raw","pattern_raw_iso"]])))
    cols=["pattern_raw","pattern_raw_sparse","pattern_raw_level","pattern_raw_iso","locked_pattern_pattern","locked_pattern_paired","locked_pattern_guarded","locked_clipped","dura_locked_pattern_pattern","dura_locked_pattern_paired","dura_locked_pattern_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2261)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2262)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_pattern_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_pattern_","dura_locked_pattern_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["pattern_"+k for k in ["raw","raw_sparse","raw_level","raw_iso"]],"locked_pattern_paired")
    prior,keys,ids=frozen_frames(PROJECTED_ROSTER)
    with np.load(ROSTER_SIGNATURE/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_pattern_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_projectedset_"+z)]).max()
                  for pre in ("","dura_") for k,z in (("paired","paired"),("guarded","guarded"),("isotropic","direction")))
        def col(k):
            return t[:,:,arms.index("pattern_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["pattern"]
        assert h[:len(history)]==history
        history=h
        row=h[-1]
        for field,observed in zip(row["fields"],row["geometry"],strict=True):
            stats.append(dict(n=n,method=field,iso=row["iso"],**observed))
    data.update(pattern_checks=checks,pattern_training=stats)
    return data


def edge_coupling_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("spur_"+k for k in ["paired","guarded","control","coherence","energy","noise","occupied","joint","named","veto","current"])
    data,x,e=physical_evaluation(EDGE_COUPLING,frames,arms,y,day,scene,records,"locked_spur_cubic",227,
                "spur_",rivals,tuple(map(tuple,[["spur_raw","spur_raw_control"],["spur_raw","spur_raw_coherence"],["spur_raw","spur_raw_noise"]])))
    cols=["spur_raw","spur_raw_control","spur_raw_coherence","spur_raw_noise","locked_spur_cubic","locked_spur_paired","locked_spur_guarded","locked_clipped","dura_locked_spur_cubic","dura_locked_spur_paired","dura_locked_spur_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2271)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2272)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_spur_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_spur_","dura_locked_spur_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["spur_"+k for k in ["raw","raw_control","raw_coherence","raw_noise"]],"locked_spur_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(EDGE_COUPLING/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_spur_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded"))
        def col(k):
            return t[:,:,arms.index("spur_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["edge"]
        assert h[:len(history)]==history
        history=h
        row=h[-1]
        for i,k in enumerate(("cubic","control","coherence","energy","noise","occupied","joint")):
            a,b,v=(row[j][i] for j in ("positive","negative","variance"))
            stats.append(dict(n=n,method=k,positive=a,negative=b,variance=v,separation=(a-b)**2/max(v,1.e-8)))
        for i,k in enumerate((-9,-8,-7,7,8,9)):
            checks[-1].update({key+"_"+str(k):row[key][i] for key in ("above_noise","median_snr","magnitude")})
    data.update(spur_checks=checks,spur_training=stats)
    return data


def nested_tilt_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("ntilt_"+k for k in ["paired","guarded","original","recenter","linear","sparse","isotropic","veto","admit","latest","initial"])
    data,x,e=physical_evaluation(NESTED_TILT,frames,arms,y,day,scene,records,"locked_ntilt_tilted",229,
                "ntilt_",rivals,tuple(map(tuple,[["ntilt_raw","ntilt_raw_original"],["ntilt_raw","ntilt_raw_sparse"],["ntilt_raw","ntilt_raw_iso"]])))
    cols=["ntilt_raw","ntilt_raw_original","ntilt_raw_sparse","ntilt_raw_iso","locked_ntilt_tilted","locked_ntilt_paired","locked_ntilt_guarded","locked_clipped","dura_locked_ntilt_tilted","dura_locked_ntilt_paired","dura_locked_ntilt_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2291)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2292)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_ntilt_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_ntilt_","dura_locked_ntilt_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["ntilt_"+k for k in ["raw","raw_original","raw_sparse","raw_iso"]],"locked_ntilt_paired")
    prior,keys,ids=frozen_frames(ROSTER_SIGNATURE)
    with np.load(NESTED_TILT/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_ntilt_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_pattern_"+z)]).max()
                  for pre in ("","dura_") for k,z in (("paired","paired"),("guarded","guarded"),("original","pattern")))
        def col(k):
            return t[:,:,arms.index("ntilt_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        h=rec["calibration"]["nested"]
        assert h[:len(history)]==history
        history=h
        row=h[-1]
        prev=row["previous"]
        for i,label in enumerate(("template","sparse","isotropic")):
            stats.append(dict(n=n,mode=label,outer=row["outer"],
                        **{k:row[k][i] for k in ("positive","negative","scale","slope","normalizer","initial","normalized","positive_fit")},
                        arrivals=prev["count"] if prev else None,raw_positive=prev["plain"][i] if prev else None,
                        tilted_positive=prev["tilted"][i] if prev else None))
    data.update(ntilt_checks=checks,ntilt_training=stats)
    return data


def angular_member_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("angmem_"+k for k in ["paired","guarded","fixed","label","direction","named","peak","current","veto","admit","initial"])
    data,x,e=physical_evaluation(ANGULAR_MEMBER,frames,arms,y,day,scene,records,"locked_angmem_joint",231,
                "angmem_",rivals,tuple(map(tuple,[["angmem_raw","angmem_raw_fixed"],["angmem_raw","angmem_raw_label"],["angmem_raw","angmem_raw_old"]])))
    cols=["angmem_raw","angmem_raw_fixed","angmem_raw_label","angmem_raw_old","locked_angmem_joint","locked_angmem_paired","locked_angmem_guarded","locked_clipped","dura_locked_angmem_joint","dura_locked_angmem_paired","dura_locked_angmem_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2311)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2312)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_angmem_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_angmem_","dura_locked_angmem_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["angmem_"+k for k in ["raw","raw_fixed","raw_label","raw_old"]],"locked_angmem_paired")
    prior,keys,ids=frozen_frames(PROJECTED_ROSTER)
    with np.load(ANGULAR_MEMBER/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_angmem_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_projectedset_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded","direction"))
        def col(k):
            return t[:,:,arms.index("angmem_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        rows=rec["calibration"]["angular"]
        assert rows[:len(history)]==history
        history=rows
        for k,item in zip(("member","fixed","label"),rows[-1]["training"],strict=True):
            stats.append(dict(n=n,mode=k,**item))
    data.update(angmem_checks=checks,angmem_training=stats)
    return data


def prequential_mix_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("premix_"+k for k in ["paired","guarded","direction","absolute","uniform","negatives","positive","exact","logit","current","later"])
    data,x,e=physical_evaluation(PREQUENTIAL_MIX,frames,arms,y,day,scene,records,"locked_premix_balanced",232,
                "premix_",rivals,tuple(map(tuple,[["premix_raw","premix_raw_direction"],["premix_raw","premix_raw_absolute"],["premix_raw","premix_raw_uniform"]])))
    cols=["premix_raw","premix_raw_direction","premix_raw_absolute","premix_raw_uniform","locked_premix_balanced","locked_premix_paired","locked_premix_guarded","locked_clipped","dura_locked_premix_balanced","dura_locked_premix_paired","dura_locked_premix_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2321)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2322)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_premix_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_premix_","dura_locked_premix_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["premix_"+k for k in ["raw","raw_direction","raw_absolute","raw_uniform"]],"locked_premix_paired")
    prior,keys,ids=frozen_frames(PROJECTED_ROSTER)
    with np.load(PREQUENTIAL_MIX/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_premix_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_projectedset_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded","direction"))
        def col(k):
            return t[:,:,arms.index("premix_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        rows=rec["calibration"]["prequential"]
        assert rows[:len(history)]==history
        if rows:
            v=rows[-1]
            weights=history[-1]["weights"] if history else [.2]*5
            assert np.allclose(weights,v["prior"],rtol=0.,atol=1.e-12)
            losses=np.array(v["loss"])
            w=np.array(weights)*np.exp(-.5*(n-v["old"])*(losses[0]+losses[1]))
            assert np.allclose(w/w.sum(),v["weights"],rtol=0.,atol=1.e-10)
            for j,name in enumerate(("direction","absolute","binary_angle","binary","neutral")):
                stats.append(dict(n=n,old=v["old"],count=v["count"],mode=name,
                           prior=weights[j],after=v["weights"][j],known=losses[0,j],foreign=losses[1,j],
                           full=losses[2,j],nonnegative=v["incoming"][j],pre_loss=v["forecast"][0],
                           equal_loss=v["forecast"][4],pre_positive=v["positive"][0],equal_positive=v["positive"][4]))
        history=rows
    data.update(premix_checks=checks,premix_training=stats)
    return data


def two_scatter_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("twosc_"+k for k in ["paired","guarded","span","empirical","spherical","best","named","veto","admit","current","later"])
    data,x,e=physical_evaluation(TWO_SCATTER,frames,arms,y,day,scene,records,"locked_twosc_full",233,
                "twosc_",rivals,tuple(map(tuple,[["twosc_raw","twosc_raw_span"],["twosc_raw","twosc_raw_emp"],["twosc_raw","twosc_raw_iso"]])))
    cols=["twosc_raw","twosc_raw_span","twosc_raw_emp","twosc_raw_iso","locked_twosc_full","locked_twosc_paired","locked_twosc_guarded","locked_clipped","dura_locked_twosc_full","dura_locked_twosc_paired","dura_locked_twosc_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2331)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2332)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_twosc_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_twosc_","dura_locked_twosc_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["twosc_"+k for k in ["raw","raw_span","raw_emp","raw_iso"]],"locked_twosc_paired")
    prior,keys,ids=frozen_frames(JOINT_HISTORY)
    with np.load(TWO_SCATTER/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_twosc_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_history_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded"))
        def col(k):
            return t[:,:,arms.index("twosc_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        rows=rec["calibration"]["scatter"]
        assert rows[:len(history)]==history
        history=rows
        v=rows[-1]
        for j,name in enumerate(("full","span","empirical","spherical","best")):
            stats.append(dict(mode=name,**{k:q for k,q in v.items() if k not in ("known","foreign","slope")},
                         known=v["known"][j],foreign=v["foreign"][j],slope=v["slope"][j]))
    data.update(twosc_checks=checks,twosc_training=stats)
    return data


def packet_precision_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("ppr_"+k for k in ["paired","guarded","active","ambient","all","span","full","peak","named","later","current"])
    data,x,e=physical_evaluation(PACKET_PRECISION,frames,arms,y,day,scene,records,"locked_ppr_null",234,
                "ppr_",rivals,tuple(map(tuple,[["ppr_raw","ppr_raw_active"],["ppr_raw","ppr_raw_ambient"],["ppr_raw","ppr_raw_all"]])))
    cols=["ppr_raw","ppr_raw_active","ppr_raw_ambient","ppr_raw_all","locked_ppr_null","locked_ppr_paired","locked_ppr_guarded","locked_clipped","dura_locked_ppr_null","dura_locked_ppr_paired","dura_locked_ppr_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2341)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2342)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_ppr_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_ppr_","dura_locked_ppr_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["ppr_"+k for k in ["raw","raw_active","raw_ambient","raw_all"]],"locked_ppr_paired")
    prior,keys,ids=frozen_frames(TWO_SCATTER)
    with np.load(PACKET_PRECISION/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_ppr_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_twosc_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded","span","full"))
        def col(k):
            return t[:,:,arms.index("ppr_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        rows=rec["calibration"]["precision"]
        assert rows[:len(history)]==history
        history=rows
        v=rows[-1]
        for j,name in enumerate(("null","active","ambient","all","span","full","peak")):
            stats.append(dict(n=n,mode=name,rank=v["rank"],active=v["active"],known=v["known"][j],
                         foreign=v["foreign"][j],slope=v["slope"][j],pos=v["pos_precision"][0],
                         neg=v["neg_precision"][0],pos_all=v["pos_precision"][1],neg_all=v["neg_precision"][1]))
    data.update(ppr_checks=checks,ppr_training=stats)
    return data


def prior_arrival_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("arrivalp_"+k for k in ["paired","guarded","new","relative","span","outer","increment","positive","all","admit","combined"])
    data,x,e=physical_evaluation(PRIOR_ARRIVAL,frames,arms,y,day,scene,records,"locked_arrivalp_conditional",235,
                "arrivalp_",rivals,tuple(map(tuple,[["arrivalp_raw","arrivalp_raw_new"],["arrivalp_raw","arrivalp_raw_span"],["arrivalp_raw","arrivalp_raw_outer"]])))
    cols=["arrivalp_raw","arrivalp_raw_new","arrivalp_raw_span","arrivalp_raw_outer","locked_arrivalp_conditional","locked_arrivalp_paired","locked_arrivalp_guarded","locked_clipped","dura_locked_arrivalp_conditional","dura_locked_arrivalp_paired","dura_locked_arrivalp_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2351)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2352)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_arrivalp_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_arrivalp_","dura_locked_arrivalp_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["arrivalp_"+k for k in ["raw","raw_new","raw_span","raw_outer"]],"locked_arrivalp_paired")
    prior,keys,ids=frozen_frames(PACKET_PRECISION)
    with np.load(PRIOR_ARRIVAL/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_arrivalp_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_ppr_"+k)]).max()
                  for pre in ("","dura_") for k in ("paired","guarded","all"))
        def col(k):
            return t[:,:,arms.index("arrivalp_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        assert np.max(abs(a[:,:6]))==0.
        rows=rec["calibration"]["population"]
        assert rows[:len(history)]==history
        history=rows
        if rows:
            v=rows[-1]
            for j,name in enumerate(("conditional","new","relative","span","outer","increment","old")):
                stats.append(dict(n=n,mode=name,old=v["old"],outside=v["outside"],fraction=v["fraction"],
                             known=v["known"][j],foreign=v["foreign"][j],slope=v["slope"][j]))
    data.update(arrivalp_checks=checks,arrivalp_training=stats)
    return data


def balanced_gallery_diagnostics(frames,arms,y,day,scene,records):
    rivals=tuple("bgal_"+k for k in ["paired","guarded","column","center","include","binary","original","absolute","named","latest","later"])
    data,x,e=physical_evaluation(BALANCED_GALLERY,frames,arms,y,day,scene,records,"locked_bgal_sink",236,
                "bgal_",rivals,tuple(map(tuple,[["bgal_raw","bgal_raw_column"],["bgal_raw","bgal_raw_original"],["bgal_raw","bgal_raw_binary"]])))
    cols=["bgal_raw","bgal_raw_column","bgal_raw_original","bgal_raw_binary","locked_bgal_sink","locked_bgal_paired","locked_bgal_guarded","locked_clipped","dura_locked_bgal_sink","dura_locked_bgal_paired","dura_locked_bgal_guarded","dura_locked_clipped"]
    data["selected_ranking"]=selected_ranking(frames,arms,y,day,cols)
    data["wrong_names"]=wrong_name_panel(frames,arms,y,day,cols,2361)
    data["new_names"]=new_name_evidence(frames,arms,y,day,cols,2362)
    data["boundary_changes"]=boundary_changes(frames,arms,y,[a for a in arms if a.startswith("locked_bgal_")]+["locked_clipped"])
    methods=[a for a in arms if a.startswith(("locked_bgal_","dura_locked_bgal_"))]
    data["chronology"]=chronological_errors(frames,arms,y,day,methods)
    data["opposing"]=conditional_errors(frames,arms,y,day,
          ["bgal_"+k for k in ["raw","raw_column","raw_original","raw_binary"]],"locked_bgal_paired")
    prior,keys,ids=frozen_frames(PROJECTED_ROSTER)
    with np.load(BALANCED_GALLERY/"osr/observations.npz",allow_pickle=False) as f:
        assert np.array_equal(ids,f["ids"])
    checks,history,stats=[],[],[]
    past=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        error=max(abs(t[:,:,arms.index(pre+"locked_bgal_"+k)]-
                        prior[n][0][:,:,keys.index(pre+"locked_projectedset_"+("direction" if k=="original" else k))]).max()
                  for pre in ("","dura_") for k in ("paired","guarded","original"))
        def col(k):
            return t[:,:,arms.index("bgal_"+k)]
        a=col("raw")
        drift=abs(a[:,:past.shape[1]]-past).max() if past is not None else 0.
        checks.append(dict(n=n,count=a.size,controls=float(error),fixed=float(drift)))
        past=a
        rows=rec["calibration"]["popularity"]
        assert rows[:len(history)]==history
        history=rows
        v=rows[-1]
        incoming=v["arrival"]
        for j,name in enumerate(("sink","column","center","include","binary","original")):
            stats.append(dict(n=n,mode=name,pre=v["pre"],post=v["post"],steps=v["steps"],
                         width=v["range"],shift=v["deltas"][j],count=incoming["count"] if incoming else 0,
                         kl=incoming["kl"][j] if incoming else None,top=incoming["top"][j] if incoming else None))
    data.update(bgal_checks=checks,bgal_training=stats)
    return data


def component_agreement_diagnostics(frames,arms,y,day,scene,records):
    raw=["component_cal","component_uncal","component_joint","component_native"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r220"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(COMPONENT_AGREEMENT/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        a=t[:,:,arms.index("component_cal")]
        assert not np.any(a[:,:6])
        drift=np.max(abs(a[:,:previous.shape[1]]-previous)) if previous is not None else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_vote_coupled")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            for i,key in enumerate(("coupled","local","joint","native_joint","prototype","simplex","average")):
                stats.append(dict(n=n,key=key,count=arrival["count"],prior=rec["prior"][i],
                          raw=arrival["mean"][i],normalized=arrival["predicted"][i],bias=rec["bias"][i]))
        for pre in ("","dura_"):
            primary=pre+"locked_vote_coupled"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def component_tail_diagnostics(frames,arms,y,day,scene,records):
    raw=["tail_cal","tail_mass","tail_plain","tail_cosine"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(COMPONENT_TAIL/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_etail_plain")]-
                       prior[n][0][:,:,keys.index(pre+"locked_vote_coupled")])) for pre in ("","dura_")))
        a=t[:,:,arms.index("tail_cal")]
        assert not np.any(a[:,:6])
        drift=np.max(abs(a[:,:previous.shape[1]]-previous)) if previous is not None else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_etail_student")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            for i,key in enumerate(("student","mass","cosine","spread","candidate","plain","power")):
                stats.append(dict(n=n,key=key,count=arrival["count"],reference=arrival["reference"],
                       fraction=arrival["fraction"][i],exp_mean=arrival["exp_mean"][i]))
        for pre in ("","dura_"):
            primary=pre+"locked_etail_student"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def component_peak_diagnostics(frames,arms,y,day,scene,records):
    raw=["peak_common","peak_raw","peak_plain","peak_both"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(COMPONENT_PEAK/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_cpeak_plain")]-
                       prior[n][0][:,:,keys.index(pre+"locked_vote_coupled")])) for pre in ("","dura_")))
        a=t[:,:,arms.index("peak_common")]
        assert not np.any(a[:,:6])
        drift=np.max(abs(a[:,:previous.shape[1]]-previous)) if previous is not None else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_cpeak_common")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            for i,key in enumerate(("common","raw","native","mean","both","difference","plain")):
                stats.append(dict(n=n,key=key,count=arrival["count"],reference=arrival["reference"],
                       log_mean=arrival["mean"][i],fraction=arrival["fraction"][i],exp_mean=arrival["exp_mean"][i]))
        for pre in ("","dura_"):
            primary=pre+"locked_cpeak_common"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def group_risk_diagnostics(frames,arms,y,day,scene,records):
    raw=["group_cal","group_base","group_raw","group_selected"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(GROUP_RISK/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_grisk_agreement")]-
                       prior[n][0][:,:,keys.index(pre+"locked_vote_coupled")])) for pre in ("","dura_")))
        src=np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r240"/"osr"/f"choices-{n}.npz",allow_pickle=False)
        assert np.array_equal(src["ids"],ids) and tuple(src["names"])==tuple(names)
        prev_cols=src["arms"].tolist()
        f=src["scores"]
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_grisk_plain")]-
                        f[:,:,prev_cols.index(pre+"locked_cpeak_raw")])) for pre in ("","dura_")))
        src.close()
        a=t[:,:,arms.index("group_cal")]
        assert not np.any(a[:,:6])
        drift=np.max(abs(a[:,:previous.shape[1]]-previous)) if previous is not None else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_grisk_group")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            for i,key in enumerate(("group","selected","other","plain","agreement")):
                stats.append(dict(n=n,key=key,count=arrival["count"],reference=arrival["reference"],
                       uncorrected=arrival["mean"][i],fraction=arrival["fraction"][i],exp_mean=arrival["exp_mean"][i]))
        for pre in ("","dura_"):
            primary=pre+"locked_grisk_group"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def group_transport_diagnostics(frames,arms,y,day,scene,records):
    raw=["scaled_group","scaled_winner","scaled_share","scaled_plain"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(GROUP_TRANSPORT/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_gscale_agreement")]-
                       prior[n][0][:,:,keys.index(pre+"locked_vote_coupled")])) for pre in ("","dura_")))
        src=np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r240"/"osr"/f"choices-{n}.npz",allow_pickle=False)
        assert np.array_equal(src["ids"],ids) and tuple(src["names"])==tuple(names)
        prev_cols=src["arms"].tolist()
        f=src["scores"]
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_gscale_plain")]-
                        f[:,:,prev_cols.index(pre+"locked_cpeak_raw")])) for pre in ("","dura_")))
        src.close()
        with np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r241"/"osr"/f"choices-{n}.npz",allow_pickle=False) as parent:
            assert np.array_equal(parent["ids"],ids) and tuple(parent["names"])==tuple(names)
            cols=parent["arms"].tolist()
            s0=parent["scores"]
            err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_gscale_group")]-
                            s0[:,:,cols.index(pre+"locked_grisk_group")])) for pre in ("","dura_")))
        a=t[:,:,arms.index("scaled_group")]
        assert not np.any(a[:,:6])
        drift=np.max(abs(a[:,:previous.shape[1]]-previous)) if previous is not None else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_gscale_scaled")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            for i,key in enumerate(("scaled","group","winner","share","plain","agreement","recent")):
                stats.append(dict(n=n,key=key,count=arrival["count"],reference=arrival["reference"],
                       uncorrected=arrival["mean"][i],fraction=arrival["fraction"][i],exp_mean=arrival["exp_mean"][i]))
        for pre in ("","dura_"):
            primary=pre+"locked_gscale_scaled"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def delayed_group_diagnostics(frames,arms,y,day,scene,records):
    raw=["delay_new","delay_hold","delay_first","delay_unconditional"]
    controls=["locked_clipped","locked_history_paired","locked_history_guarded"]
    methods=[k for k in arms if k.startswith("locked_")]
    both=methods+["dura_"+k for k in methods]
    data=dict(new_names=new_name_evidence(frames,arms,y,day,raw+both,2382),
              opposing=conditional_errors(frames,arms,y,day,raw,"locked_history_paired"),
              chronology=chronological_errors(frames,arms,y,day,both),
              boundary_changes=boundary_changes(frames,arms,y,methods))
    baseline=ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r238"
    prior,keys,ids=frozen_frames(baseline)
    checks,stats,pairs=[],[],[]
    rng=np.random.default_rng(2383)
    previous=None
    for n,rec in zip(SIZES,records,strict=True):
        t,s,names,p=frames[n]
        assert names==prior[n][2] and np.array_equal(p,prior[n][3])
        with np.load(DELAYED_GROUP/"osr"/f"choices-{n}.npz",allow_pickle=False) as f:
            assert np.array_equal(ids,f["ids"])
        err=max(np.max(abs(t[:,:,arms.index(pre+k)]-prior[n][0][:,:,keys.index(pre+k)]))
                for pre in ("","dura_") for k in controls)
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_dgroup_agreement")]-
                       prior[n][0][:,:,keys.index(pre+"locked_vote_coupled")])) for pre in ("","dura_")))
        src=np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r240"/"osr"/f"choices-{n}.npz",allow_pickle=False)
        assert np.array_equal(src["ids"],ids) and tuple(src["names"])==tuple(names)
        prev_cols=src["arms"].tolist()
        f=src["scores"]
        err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_dgroup_plain")]-
                        f[:,:,prev_cols.index(pre+"locked_cpeak_raw")])) for pre in ("","dura_")))
        src.close()
        with np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r241"/"osr"/f"choices-{n}.npz",allow_pickle=False) as parent:
            assert np.array_equal(parent["ids"],ids) and tuple(parent["names"])==tuple(names)
            cols=parent["arms"].tolist()
            s0=parent["scores"]
            err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_dgroup_group")]-
                            s0[:,:,cols.index(pre+"locked_grisk_group")])) for pre in ("","dura_")))
        with np.load(ROOT/"20261230-phase2-osr-aligned-wisig-s2026092701-r242"/"osr"/f"choices-{n}.npz",allow_pickle=False) as parent:
            assert np.array_equal(parent["ids"],ids) and tuple(parent["names"])==tuple(names)
            cols=parent["arms"].tolist()
            s1=parent["scores"]
            err=max(err,max(np.max(abs(t[:,:,arms.index(pre+"locked_dgroup_hold")]-
                            s1[:,:,cols.index(pre+"locked_gscale_scaled")])) for pre in ("","dura_")))
        a=t[:,:,arms.index("delay_new")]
        if n==6:assert not np.any(a)
        frozen={6:0,11:0,16:6,26:11}[n]
        drift=np.max(abs(a[:,:frozen]-previous[:,:frozen])) if frozen else 0.
        previous=a
        reconstructed=max(np.max(abs(t[:,:,arms.index(pre+"locked_dgroup_delayed")]-
                         (t[:,:,arms.index(pre+"locked_history_paired")]+np.tanh(.5*a)))) for pre in ("","dura_"))
        checks.append(dict(n=n,count=a.size,controls=float(err),drift=float(drift),coupled=float(reconstructed)))
        arrival=rec["arrival"]
        if arrival:
            stats.append(dict(n=n,**arrival))
        for pre in ("","dura_"):
            primary=pre+"locked_dgroup_delayed"
            u=panel_auc(y,n,s[:,arms.index(primary)])
            for k in methods:
                if pre+k==primary:
                    continue
                v=panel_auc(y,n,s[:,arms.index(pre+k)])
                pairs.append(dict(n=n,arm=primary,control=pre+k,auc=float(u.mean()),reference=float(v.mean()),
                                  **bootstrap(u-v,rng)))
    return dict(data,vote_checks=checks,vote_training=stats,vote_contrasts=pairs)


def frozen_frames(run):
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
    return frames,arms,ids


def main(run=RUN,*,flow=False):
    read=lambda p: json.loads(p.read_text(encoding="utf8"))
    frames,arms,ids=frozen_frames(run)
    truth=read(TRUTH)
    keys={r["id"]:r for r in truth["queries"]}
    assert len(ids)==len(set(ids))==len(keys) and set(ids)==set(keys)
    y=np.array([keys[i]["y"] for i in ids])
    day=np.array([keys[i]["day"] for i in ids])
    assert np.array_equal(np.bincount(y),np.full(36,48)) and len(set(day))==2
    if run==ANCHORS:
        return insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),161)
    if run==ASSIGNMENT:
        return insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),162)
    if run==NOMINATION and flow:
        return admission_strata(frames,arms,y)
    if run==DELAYED_GROUP:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return delayed_group_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==GROUP_TRANSPORT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return group_transport_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==GROUP_RISK:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return group_risk_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==COMPONENT_PEAK:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return component_peak_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==COMPONENT_TAIL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return component_tail_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==COMPONENT_AGREEMENT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return component_agreement_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==BALANCED_GALLERY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return balanced_gallery_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PRIOR_ARRIVAL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return prior_arrival_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PACKET_PRECISION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return packet_precision_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==TWO_SCATTER:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return two_scatter_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PREQUENTIAL_MIX:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return prequential_mix_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ANGULAR_MEMBER:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return angular_member_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==NESTED_TILT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return nested_tilt_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==EDGE_COUPLING:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return edge_coupling_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ROSTER_SIGNATURE:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return roster_signature_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==IMPOSTOR_PRECISION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return impostor_precision_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PROJECTED_ROSTER:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return projected_roster_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==SET_LOGISTIC:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return set_logistic_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ORBIT_RADIUS:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return orbit_radius_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==CONDITIONAL_ALIGNMENT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return conditional_alignment_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==TANGENT_IDENTITY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return tangent_identity_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==SPHERICAL_IDENTITY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return spherical_identity_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PAIRED_REVISION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return paired_revision_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ENTRY_COHORT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return entry_cohort_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==JOINT_HISTORY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return joint_history_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==MATCHED_SELECTION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return matched_selection_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ARRIVAL_ERRORS:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return arrival_errors_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==DELETION_LIKELIHOOD:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return deletion_likelihood_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==CROSS_VIEW:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return cross_view_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==SUPPORT_SPAN:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return support_span_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==OLD_SPACE:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return old_space_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==INITIAL_HEAD:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return initial_head_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==RANK_GATE:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return rank_gate_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==CONDITIONAL_BIRTH:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return conditional_birth_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==BIRTH_WITNESS:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return birth_witness_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PROTECTED_COHORT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return protected_cohort_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==WITHIN_CLOCK:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return within_clock_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ASSOCIATION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return association_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PREQUENTIAL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return prequential_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==RELATION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return relation_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==INNOVATION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return innovation_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==MATRIXGP:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return matrix_gp_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==FIELD_GP:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return field_gp_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==FINITE_FIELD:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return finite_field_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==PILOT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return pilot_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==TEMPORAL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return temporal_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==MATCHED:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return matched_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ORBITCOV:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return orbit_covariance_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==HAAR:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return haar_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==BISPECTRUM:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return bispectrum_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==POOL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return pool_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==INTEGRAL:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return integral_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ENVELOPE_MEMORY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return envelope_memory_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==COHERENCE:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return coherence_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==TILT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return tilt_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==CARRIER:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return carrier_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==OSCILLATOR:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return oscillator_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==TRANSIENT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return transient_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ERROR_SELECTION:
        if flow:
            return selection_history_effect(frames,arms,y,day)
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return error_selection_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==REPEATABILITY:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return repeatability_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==SCATTER:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return scatter_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==DISJOINT:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return disjoint_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==EXCLUDED_CLAIM:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return excluded_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==CONDITIONAL_CHOICE:
        if flow:
            return frontend_stability(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),
                                      ("locked_clipped","birth_uniform","review_direct_calibrated",
                                       "review_direct_soft","review_direct_full","review_difference_mixed"),
                                      ("shot_soft","shot_full","shot_calibrated"))
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return choice_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==ENROLLMENT_SELECTION:
        records=read(run/"summary/status.json")["costs"]["osr"]["records"]
        return enrollment_contrasts(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),records)
    if run==SHOT_SPREAD:
        if flow:
            return shot_bounds(frames,arms,y,ids)
        return shot_contrasts(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
    if run==VIEW_CONDITIONAL:
        if flow:
            return additional_bounds(frames,arms,y)
        return view_contrasts(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),ids)
    if run==SCALE_PRIOR:
        if flow:
            return scale_limits(frames,arms,y)
        return scale_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
    if run==PROJECTED:
        return projected_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
    if run==COUPLED:
        if flow:
            return conditional_reversal(frames,arms,ids,y,day,np.array([keys[i]["scene"] for i in ids]))
        return coupled_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
    if run==RENEWAL:
        return renewal_diagnostics(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
    if run==PREDICTIVE_TAIL:
        if flow:
            return gate_limits(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]))
        data=insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),167)
        data.update(admission_strata(frames,arms,y,("birth_student","birth_mixture")))
        data["state_probabilities"]=state_probabilities(frames,arms,y,day,("student","student_right","merged"))
        data.update(tail_audit(frames,arms,y,day))
        return data
    if run==THREE_STATE:
        data=insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),166)
        data.update(admission_strata(frames,arms,y,("birth_mixture","birth_uniform")))
        data["state_probabilities"]=state_probabilities(frames,arms,y,day)
        return data
    if run==COMPLEMENT:
        data=insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),165)
        data.update(admission_strata(frames,arms,y,("birth_span_guard","birth_uniform")))
        data["matched_claim"]=alternative_rank(frames,arms,y,day)["matched_claim"]
        return data
    if run==ALTERNATIVE:
        if flow:
            return alternative_rank(frames,arms,y,day)
        data=insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),164)
        data.update(admission_strata(frames,arms,y,("birth_guard","birth_uniform")))
        return data
    if run==NOMINATION:
        return insertion_pairs(frames,arms,y,day,np.array([keys[i]["scene"] for i in ids]),163)
    if run==PAGR:
        return recovery_pairs(frames,arms,ids,y,day,np.array([keys[i]["scene"] for i in ids]))
    if flow:
        return registration_flow(frames,arms,y,day)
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
    if run==ENVELOPE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],activation=[],dominance=[])
        pairs=(("dual","conditional"),("absolute","conditional"),
               ("locked_dual","locked_conditional"),("locked_dual","locked_contrast"),
               ("locked_upper","locked_conditional"),("locked_lower","locked_conditional"),
               ("locked_relative","locked_conditional"),("locked_recentered","locked_conditional"),
               ("locked_relative_recentered","locked_conditional"))
    if run==DIRECTIONAL:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],dominance=[])
        pairs=(("vmf_band","conditional"),("vmf_band","vmf_moved"),("vmf_band","vmf_global"),
               ("vmf_band","vmf_linear"),("bands","interleaved"),("tones","conditional"),
               ("locked_vmf_band","locked_conditional"),("locked_vmf_band","locked_plane"),
               ("locked_vmf_band","locked_vmf_moved"),("locked_vmf_band","locked_vmf_global"),
               ("locked_vmf_band","locked_vmf_linear"))
    if run==COHORT:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],dominance=[],
                       fluctuations=[],cofluctuation=[])
        pairs=(("innovation","conditional"),("innovation","centered"),("innovation","rotated"),
               ("innovation","opposite"),("innovation","mean"),("innovation","between"),
               ("strongest","conditional"),("profile","other_profile"),
               ("locked_innovation","locked_conditional"),("locked_innovation","locked_plane"),
               ("locked_innovation","locked_mean"),("locked_innovation","locked_rotated"),
               ("locked_innovation","locked_opposite"),("locked_innovation","locked_centered"))
    if run==BIVARIATE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],moments=[])
        pairs=(("joint_qda","conditional"),("joint_qda","matched"),("joint_qda","single"),
               ("joint_qda","pooled"),("joint_qda","diagonal"),("joint_qda","reversed"),
               ("joint_qda","given_other"),("locked_joint_qda","locked_conditional"),
               ("locked_joint_qda","locked_innovation"),("locked_joint_qda","locked_matched"),
               ("locked_joint_qda","locked_diagonal"),("locked_joint_qda","locked_pooled"),
               ("locked_joint_qda","locked_reversed"))
    if run==SELECTION:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],proxy=[])
        pairs=(("utility","conditional"),("utility","joint_qda"),("utility","selected_hit"),
               ("utility","selected_member"),("utility","flat"),("utility","hard"),
               ("utility","two_dim"),("utility","shared"),("locked_utility","locked_conditional"),
               ("locked_utility","locked_joint_qda"),("locked_utility","locked_flat"),
               ("locked_utility","locked_two_dim"),("locked_utility","locked_selected_hit"))
    if run==READOUT:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],proxy=[],votes=[])
        pairs=(("readout_qda","utility"),("linear","utility"),("linear","conditional"),
               ("linear","linear_pair"),("linear","linear_hit"),("linear","linear_member"),
               ("linear","linear_three"),("linear","linear_raw"),("linear","linear_restored"),
               ("locked_linear","locked_conditional"),("locked_linear","locked_utility"),
               ("locked_linear","locked_linear_pair"),("locked_linear","locked_linear_three"),
               ("locked_linear","locked_linear_restored"),("locked_readout_qda","locked_utility"))
    if run==ALTERNATE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],changes=[],
                       alternatives=[],miss_pairs=[],rank_shift=[])
        pairs=(("confirmed","uniform"),("confirmed","displaced"),("confirmed","raw_select"),
               ("confirmed","restored_select"),("confirmed","peak"),("confirmed","joint"),
               ("locked_confirmed","locked_conditional"),("locked_uniform","locked_conditional"),
               ("locked_displaced","locked_conditional"),("locked_confirmed","locked_uniform"),
               ("locked_confirmed","locked_displaced"),("locked_confirmed","current_confirmed"))
    if run==AGGREGATE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],changes=[],
                       alternatives=[],miss_pairs=[],rank_shift=[],invariants=[],composition=[])
        pairs=(("mean_other","uniform"),("mean_other","background"),("mean_other","within"),
               ("mean_other","trim_peak"),("mean_other","peak"),("mean_other","dispersion"),
               ("mean_other","paired"),("paired","unpaired"),("mean_other","ratio_pool"),
               ("locked_mean_other","locked_conditional"),("locked_mean_other","locked_uniform"),
               ("locked_mean_other","locked_trim_peak"),("locked_mean_other","current_mean"),
               ("rank_mean","locked_conditional"),("rank_uniform","locked_conditional"),
               ("locked_mean_other","rank_mean"))
    if run==DIFFICULTY:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],difficulty=[])
        pairs=(("mean_other","quality"),("mean_other","residual"),("mean_other","reverse_residual"),
               ("raw_quality","restored_quality"),("residual","raw_residual"),
               ("residual","restored_residual"),("residual","between_residual"),("adjusted","conditional"),
               ("locked_adjusted","locked_conditional"),("locked_correct_both","locked_mean_other"),
               ("locked_correct_both","locked_conditional"),("locked_correct_both","locked_residual"),
               ("locked_correct_both","locked_adjusted_mean"),("locked_residual","locked_mean_other"),
               ("locked_restored_residual","locked_mean_other"),("locked_quality","locked_mean_other"))
    if run==RELIABILITY:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[])
        pairs=(("coupled","constant"),("coupled","rotated"),("coupled","balanced"),
               ("coupled","hit_only"),("coupled","claim_only"),("claim_only","conditional"),
               ("locked_coupled","locked_conditional"),("locked_coupled","locked_mean_other"),
               ("locked_coupled","locked_constant"),("locked_coupled","locked_rotated"),
               ("locked_coupled","locked_hit_only"),("locked_coupled","locked_claim_only"),
               ("locked_coupled_union","locked_mean_other"),("locked_claim_only","locked_conditional"))
    if run==PRECISION:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],directions=[])
        pairs=(("precision","conditional"),("precision","query_weight"),("precision","support_weight"),
               ("precision","population"),("precision","moved"),("precision","inverted"),
               ("raw_weight","restored_weight"),("shrunk","conditional"),("shrunk","shrunk_moved"),
               ("shrunk","energy"),("locked_precision","locked_conditional"),("locked_precision","locked_moved"),
               ("locked_precision","locked_population"),("locked_precision_union","locked_mean_other"))
    if run==TANGENT:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],axis_changes=[])
        pairs=(("fisher","conditional"),("fisher","uncorrected"),("fisher","whiten"),
               ("fisher","fisher_moved"),("fisher","scrambled"),("fisher","trace_only"),
               ("fisher","orientation"),("tangent","conditional"),("tangent","radial"),
               ("tangent","phase_plane"),("tangent","tangent_moved"),("tangent_fisher","tangent"),
               ("locked_fisher","locked_conditional"),("locked_fisher","locked_fisher_moved"),
               ("locked_fisher","locked_scrambled"),("locked_tangent","locked_conditional"),
               ("locked_tangent","locked_tangent_moved"),("locked_blend","locked_conditional"),
               ("locked_fisher_union","locked_mean_other"),("locked_tangent_union","locked_mean_other"))
    if run==AXIS_UPDATE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],axis_flow=[],axis_pairs=[])
        pairs=(("tangent","first"),("tangent","birth"),("tangent","prior_shared"),("tangent","stable"),
               ("tangent","jackknife"),("stable","constant_shrink"),("axis_update","locked_tangent"),
               ("axis_update","reverse_update"),("axis_update","locked_conditional"),
               ("axis_update","stable_update"),("axis_update","relax_only"),("axis_update","tighten_only"),
               ("locked_tangent","locked_birth"),("locked_tangent","locked_first"),
               ("union_update","locked_tangent_union"),("locked_stable","locked_tangent"))
    if run==COMPONENTS:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],components=[],component_pairs=[])
        pairs=tuple(("locked_smoothed",k) for k in ("locked_tangent","axis_update","locked_mean_other",
                    "locked_conditional","locked_birth_score","locked_smooth_base","locked_smooth_linear",
                    "locked_smooth_all","smoothed"))+(("locked_smoothed_union","locked_tangent_union"),)
    if run==RANDOM_EFFECTS:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],predictive_terms=[])
        pairs=tuple(("predictive",k) for k in ("conditional","tangent","two_paths","raw_only","dura_only",
                    "unadjusted","displaced_dura","shuffled_ids","cross_term","probe_term","path_difference",
                    "single_shot","uncorrected"))+(
                    ("locked_predictive","locked_tangent"),("locked_predictive","locked_conditional"),
                    ("locked_predictive_union","locked_tangent_union"))
    if run==ANGULAR:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],predictive_terms=[],angular_terms=[])
        pairs=tuple(("angular",k) for k in ("predictive","conditional","tangent","mean_direction","shape",
                    "normalized_cross","cosine","angular_plain","angular_separate","angular_displaced",
                    "angular_sham","angular_local","local_cosine"))+(
                    ("locked_angular","locked_tangent"),("locked_angular","locked_predictive"),
                    ("locked_angular_union","locked_tangent_union"))
    if run==OFFSETS:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[])
        pairs=tuple(("offset_angular",k) for k in ("angular","rotated_angular","znorm_angular",
                    "center_angular","full_angular","tangent"))+(
                    ("offset_tangent","tangent"),("offset_conditional","conditional"),
                    ("offset_angular_plain","angular_plain"),("locked_offset_angular","locked_angular"),
                    ("locked_offset_angular","locked_tangent"),("locked_offset_angular_union","locked_angular_union"),
                    ("locked_offset_tangent_union","locked_tangent_union"))
    if run==RANK:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],proxy_rank=[])
        pairs=tuple(("rank_angular",k) for k in ("offset_angular","angular","solo_angular","first_angular",
                    "reverse_angular","always_angular","tangent"))+(
                    ("rank_tangent","offset_tangent"),("rank_conditional","offset_conditional"),
                    ("locked_rank_angular","locked_offset_angular"),("locked_rank_angular","locked_tangent"),
                    ("locked_rank_angular_union","locked_offset_angular_union"),
                    ("locked_rank_tangent_union","locked_tangent_union"))
    if run==MEMBERSHIP:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],member_rescue=[])
        pairs=tuple(("pool",k) for k in ("flat","reverse","common","conditional_pool","peak",
                    "others","named","no_rank"))+(
                    ("current_pool","locked_pool"),("current_pool","locked_tangent"),
                    ("current_pool","locked_tangent_union"),("current_pool","current_flat"),
                    ("current_flat","locked_tangent_union"),("locked_flat","locked_tangent_union"),
                    ("locked_flat","locked_tangent"),("current_no_rank","locked_tangent_union"))
    if run==HARD_PAIRS:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],member_rescue=[],
                       rejected_pairs=[],proxy_rejections=[])
        pairs=tuple(("tail",k) for k in ("uniform","independent","easy","pool","flat","average","shape",
                    "hit_tail","miss_tail"))+tuple(("locked_tail",k) for k in ("locked_tangent",
                    "locked_tangent_union","locked_flat","locked_uniform","locked_guard","current_tail"))
    if run==MONOTONE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],member_rescue=[],
                       rejected_pairs=[],proxy_rejections=[])
        pairs=tuple(("monotone",k) for k in ("signed","same_probe","ordinary","easy","equal","flat","nonleading",
                    "top","signed_probe"))+(("nonleading","flat"),("nonleading","top"),
                    ("locked_nonleading","locked_flat"),("locked_nonleading","locked_tangent_union"),
                    ("locked_nonleading","locked_tangent"))+tuple(("locked_monotone",k) for k in
                    ("locked_tangent","locked_tangent_union","locked_flat","locked_nonleading","locked_signed",
                     "locked_same_probe","current_monotone"))
    if run==INFLUENCE:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],member_rescue=[],
                       rejected_pairs=[],deletion_effect=[])
        pairs=(("nonleading","all_views"),("nonleading","drop_second"),("nonleading","drop_last"),
               ("nonleading","flat"),("drop_tangent","flat"),("drop_conditional","all_conditional"),
               ("drop_common","all_common"),("clipped","nonleading"),("clipped","all_views"),
               ("nonleading","jackknife"),("nonleading","drop_claim"),("nonleading","vote_delete"),
               ("locked_nonleading","locked_all_views"),("locked_drop_conditional","locked_all_conditional"),
               ("locked_drop_tangent","locked_flat"),("locked_drop_tangent","locked_clipped"))+tuple(
               ("locked_clipped",k) for k in ("locked_nonleading","locked_all_views","locked_tangent_union",
               "locked_tangent","locked_flat","locked_boost","locked_drop_second","locked_drop_claim"))
    if run==RAMP:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],rejected_pairs=[],accepted_pairs=[])
        pairs=tuple(("ramp",k) for k in ("steady","filter","direct","matched","first","second",
                    "raw_ramp","restored_ramp","shape","inphase","quadrature"))+(
                    ("first","second"),("first","steady"),("raw_ramp","steady"),
                    ("locked_ramp","locked_clipped"),("locked_ramp","locked_steady"),
                    ("locked_ramp","locked_filter"),("locked_ramp","locked_raw_ramp"))
    if run==FORWARD:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],rejected_pairs=[],accepted_pairs=[])
        pairs=tuple(("joint",k) for k in ("ramp","stable_joint","point","raw_joint","restored_joint",
                    "diagonal","relative","leading","trailing","sham","fixed_prior","joint_center",
                    "matched","volume"))+tuple(("locked_joint",k) for k in ("locked_clipped","locked_ramp",
                    "locked_relative","locked_stable_joint","locked_point","locked_diagonal"))+(
                    ("locked_relative","locked_clipped"),("locked_raw_joint","locked_clipped"))
    if run==FACTORIZED:
        outcome.update(persistence=[],concentration=[],repeated=[],previous=[],miss_pairs=[],
                       hit_pairs=[],composition=[],matched=[],comparison_path=[],rejected_pairs=[],accepted_pairs=[])
        pairs=tuple(("profile",k) for k in ("joint","diagonal","cross","template_cross",
                    "probe_cross","volume","cosine","quadrature","reversed_time","free_sign",
                    "separate","raw_profile","restored_profile","profile_relative"))+tuple(
                    ("locked_profile",k) for k in ("locked_clipped","locked_joint","locked_diagonal",
                    "locked_profile_relative","locked_separate","locked_ramp"))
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
                if run in (OFFSETS,RANK,MEMBERSHIP,HARD_PAIRS,MONOTONE,INFLUENCE,RAMP,FORWARD,FACTORIZED):
                    for fixed in (True,False):
                        path=comparison_path(a,nominated[ix],frames[6][3][ix],fixed)
                        if not fixed:
                            assert np.allclose([path["same"],path["max_all"],path["actual"]],
                                [stats["named_auc"],stats["max_auc"],stats["nominated_auc"]],atol=1.e-11,rtol=0.)
                        outcome["comparison_path"].append(dict(n=n,arm=arm,subset=str(label),**path))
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
        if run==ENVELOPE:
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                assert f["names"].tolist()==names
                rule=f["rules"][-1]
            modes=status["costs"]["osr"]["modes"]
            outcome["activation"].extend(activation(n,y,nominated,frames,arms,modes,rule))
            outcome["dominance"].extend(dominance(n,y,nominated,frames,arms))
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms))
        if run==COHORT:
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                assert f["names"].tolist()==names
                modes=status["costs"]["osr"]["modes"]
                outcome["fluctuations"].extend(fluctuations(n,days,table,arms,modes,f["rules"][-1]))
                outcome["cofluctuation"].extend(cofluctuation(n,days,table,arms,modes,f["rules"][-1]))
        if run in (DIRECTIONAL,COHORT,ALTERNATE,AGGREGATE):
            if run==AGGREGATE:
                with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                    assert f["names"].tolist()==names
                    aggregate_audit(n,y,days,frames,arms,f["rules"][-1],status["costs"]["osr"]["modes"],outcome)
            if run in (ALTERNATE,AGGREGATE):
                alternative_audit(n,y,days,frames,arms,pairs,outcome)
            else:
                outcome["dominance"].extend(dominance(n,y,nominated,frames,arms))
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms))
        if run==BIVARIATE:
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                assert f["names"].tolist()==names
                modes=status["costs"]["osr"]["modes"]
                outcome["moments"].extend(selected_moments(n,days,table,arms,modes,f["rules"][-1],y,nominated))
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms))
        if run in (SELECTION,READOUT):
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                assert f["names"].tolist()==names
                outcome["proxy"].extend(proxy_diagnostics(n,days,table,arms,f["rules"][-1],y,nominated))
                if run==READOUT:
                    for key in ("proxy_raw","proxy_restored"):
                        for row in proxy_diagnostics(n,days,table,arms,f["rules"][-1],y,nominated,key):
                            row["proposal"]=key
                            row["agree_vote"]=row.pop("agree_pair")
                            row["correct_vote"]=row.pop("correct_pair")
                            outcome["votes"].append(row)
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms,
                                        baseline=original_contrast(n,ids,names,nominated)))
        if run==DIFFICULTY:
            with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                assert f["names"].tolist()==names
                record=status["costs"]["osr"]["records"][SIZES.index(n)]
                difficulty_audit(n,y,days,frames,arms,f["rules"][-1],record,pairs,outcome)
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_mean_other"))
        if run in (RELIABILITY,PRECISION,TANGENT,AXIS_UPDATE,COMPONENTS,RANDOM_EFFECTS,ANGULAR,OFFSETS,RANK,MEMBERSHIP,HARD_PAIRS,MONOTONE,INFLUENCE,RAMP,FORWARD,FACTORIZED):
            record=status["costs"]["osr"]["records"][SIZES.index(n)]
            if run in (RANDOM_EFFECTS,ANGULAR):
                with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                    args=(n,y,nominated,table,arms,f["rules"][-1],day)
                    outcome["predictive_terms"].extend(predictive_terms(*args))
                    if run==ANGULAR:
                        outcome["angular_terms"].extend(predictive_terms(*args,angular=True))
            if run in (RAMP,FORWARD,FACTORIZED):
                for accepted,topic in ((False,"rejected_pairs"),(True,"accepted_pairs")):
                    rejected_pairs(n,y,nominated,actual,arms,day,pairs[:14],outcome[topic],157,
                                   reference="locked_clipped",accepted=accepted)
            if run==INFLUENCE:
                deletion_effect(n,y,nominated,actual,arms,day,outcome["deletion_effect"])
                rejected_pairs(n,y,nominated,actual,arms,day,pairs[:12],outcome["rejected_pairs"],156)
            if run in (HARD_PAIRS,MONOTONE):
                with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as f:
                    proxy_rejections(n,y,nominated,actual,arms,day,f["proxy_margin"],f["proxy_name"],
                                     outcome["proxy_rejections"])
                count,seed=(11,155) if run==MONOTONE else (9,154)
                rejected_pairs(n,y,nominated,actual,arms,day,pairs[:count],outcome["rejected_pairs"],seed)
            if run in (MEMBERSHIP,HARD_PAIRS,MONOTONE,INFLUENCE):
                with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as f:
                    outcome["member_rescue"].extend(member_audit(n,y,nominated,f["proxy"],actual,arms,record,day))
            if run==RANK:
                with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as f:
                    outcome["proxy_rank"].extend(proxy_audit(n,y,nominated,f["proxy"],actual,arms,day))
            if run==COMPONENTS and n!=SIZES[0]:
                with np.load(run/f"osr/choices-{n}.npz",allow_pickle=False) as f:
                    components(n,y,frames,arms,outcome,f["parts"].tolist(),f["shifts"])
            if run==AXIS_UPDATE:
                axis_flow(n,y,frames,arms,outcome)
            if run==TANGENT:
                outcome["axis_changes"].extend(axis_changes(n,y,table,actual,arms,nominated))
            if run==PRECISION:
                with np.load(run/f"osr/state-{n}.npz",allow_pickle=False) as f:
                    assert f["names"].tolist()==names
                    outcome["directions"].extend(support_directions(f["support"],record))
            scene=np.array([keys[i]["scene"] for i in ids])
            reliability_audit(n,y,days,day,scene,frames,arms,record,pairs,outcome)
            outcome["repeated"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_clipped" if run in (RAMP,FORWARD,FACTORIZED) else "locked_conditional"))
            outcome["previous"].extend(repeated_errors(n,y,days,nominated,actual,arms,"locked_tangent" if run in (RAMP,FORWARD,FACTORIZED) else "locked_mean_other"))
        if run in (ATTRACTION,PROJECTIVE,BANDS,CONDITIONAL,ENVELOPE,DIRECTIONAL,COHORT,BIVARIATE,SELECTION,READOUT,ALTERNATE,AGGREGATE,DIFFICULTY,RELIABILITY,PRECISION,TANGENT,AXIS_UPDATE,COMPONENTS,RANDOM_EFFECTS,ANGULAR,OFFSETS,RANK,MEMBERSHIP,HARD_PAIRS,MONOTONE,INFLUENCE,RAMP,FORWARD,FACTORIZED):
            outcome["persistence"].extend(persistence(n,*days,table,nominated,arms))
            outcome["concentration"].extend(concentration(n,*days,table,nominated,arms))
    return outcome


if __name__=="__main__":
    if sys.argv[-1:]==["--paired-draws"]:
        PAIRED_DRAWS=True
        sys.argv.pop()
    paths={():RUN,("r131",):ATTRACTION,("r132",):PROJECTIVE,("r133",):BANDS,
           ("r134",):CONDITIONAL,("r135",):ENVELOPE,("r136",):DIRECTIONAL,("r137",):COHORT,
           ("r138",):BIVARIATE,("r139",):SELECTION,("r140",):READOUT,("r141",):ALTERNATE,
           ("r142",):AGGREGATE,("r143",):DIFFICULTY,("r144",):RELIABILITY,("r145",):PRECISION,
           ("r146",):TANGENT,("r147",):AXIS_UPDATE,("r148",):COMPONENTS,("r149",):RANDOM_EFFECTS,("r150",):ANGULAR,("r151",):OFFSETS,("r152",):RANK,("r153",):MEMBERSHIP,("r154",):HARD_PAIRS,("r155",):MONOTONE,("r156",):INFLUENCE,("r157",):RAMP,("r158",):FORWARD,("r159",):FACTORIZED}
    if sys.argv[1:]==["r243"]:
        print(json.dumps(main(DELAYED_GROUP),allow_nan=False))
    elif sys.argv[1:]==["r242"]:
        print(json.dumps(main(GROUP_TRANSPORT),allow_nan=False))
    elif sys.argv[1:]==["r241"]:
        print(json.dumps(main(GROUP_RISK),allow_nan=False))
    elif sys.argv[1:]==["r240"]:
        print(json.dumps(main(COMPONENT_PEAK),allow_nan=False))
    elif sys.argv[1:]==["r239"]:
        print(json.dumps(main(COMPONENT_TAIL),allow_nan=False))
    elif sys.argv[1:]==["r238"]:
        print(json.dumps(main(COMPONENT_AGREEMENT),allow_nan=False))
    elif sys.argv[1:]==["r236"]:
        print(json.dumps(main(BALANCED_GALLERY),allow_nan=False))
    elif sys.argv[1:]==["r235"]:
        print(json.dumps(main(PRIOR_ARRIVAL),allow_nan=False))
    elif sys.argv[1:]==["r234"]:
        print(json.dumps(main(PACKET_PRECISION),allow_nan=False))
    elif sys.argv[1:]==["r233"]:
        print(json.dumps(main(TWO_SCATTER),allow_nan=False))
    elif sys.argv[1:]==["r232"]:
        print(json.dumps(main(PREQUENTIAL_MIX),allow_nan=False))
    elif sys.argv[1:]==["r231"]:
        print(json.dumps(main(ANGULAR_MEMBER),allow_nan=False))
    elif sys.argv[1:]==["r229"]:
        print(json.dumps(main(NESTED_TILT),allow_nan=False))
    elif sys.argv[1:]==["r227"]:
        print(json.dumps(main(EDGE_COUPLING),allow_nan=False))
    elif sys.argv[1:]==["r226"]:
        print(json.dumps(main(ROSTER_SIGNATURE),allow_nan=False))
    elif sys.argv[1:]==["r225"]:
        print(json.dumps(main(IMPOSTOR_PRECISION),allow_nan=False))
    elif sys.argv[1:]==["r224"]:
        print(json.dumps(main(PROJECTED_ROSTER),allow_nan=False))
    elif sys.argv[1:]==["r223"]:
        print(json.dumps(main(SET_LOGISTIC),allow_nan=False))
    elif sys.argv[1:]==["r222"]:
        print(json.dumps(main(ORBIT_RADIUS),allow_nan=False))
    elif sys.argv[1:]==["r221"]:
        print(json.dumps(main(CONDITIONAL_ALIGNMENT),allow_nan=False))
    elif sys.argv[1:]==["r219"]:
        print(json.dumps(main(TANGENT_IDENTITY),allow_nan=False))
    elif sys.argv[1:]==["r218"]:
        print(json.dumps(main(SPHERICAL_IDENTITY),allow_nan=False))
    elif sys.argv[1:]==["r217"]:
        print(json.dumps(main(PAIRED_REVISION),allow_nan=False))
    elif sys.argv[1:]==["r216"]:
        print(json.dumps(main(ENTRY_COHORT),allow_nan=False))
    elif sys.argv[1:]==["r215"]:
        print(json.dumps(main(JOINT_HISTORY),allow_nan=False))
    elif sys.argv[1:]==["r214"]:
        print(json.dumps(main(MATCHED_SELECTION),allow_nan=False))
    elif sys.argv[1:]==["r213"]:
        print(json.dumps(main(ARRIVAL_ERRORS),allow_nan=False))
    elif sys.argv[1:]==["r212"]:
        print(json.dumps(main(DELETION_LIKELIHOOD),allow_nan=False))
    elif sys.argv[1:]==["r211"]:
        print(json.dumps(main(CROSS_VIEW),allow_nan=False))
    elif sys.argv[1:]==["r210"]:
        print(json.dumps(main(SUPPORT_SPAN),allow_nan=False))
    elif sys.argv[1:]==["r209"]:
        print(json.dumps(main(OLD_SPACE),allow_nan=False))
    elif sys.argv[1:]==["r208"]:
        print(json.dumps(main(INITIAL_HEAD),allow_nan=False))
    elif sys.argv[1:]==["r207"]:
        print(json.dumps(main(RANK_GATE),allow_nan=False))
    elif sys.argv[1:]==["r206"]:
        print(json.dumps(main(CONDITIONAL_BIRTH),allow_nan=False))
    elif sys.argv[1:]==["r205"]:
        print(json.dumps(main(BIRTH_WITNESS),allow_nan=False))
    elif sys.argv[1:]==["r204"]:
        print(json.dumps(main(PROTECTED_COHORT),allow_nan=False))
    elif sys.argv[1:]==["r203"]:
        print(json.dumps(main(WITHIN_CLOCK),allow_nan=False))
    elif sys.argv[1:]==["r202"]:
        print(json.dumps(main(ASSOCIATION),allow_nan=False))
    elif sys.argv[1:]==["r201"]:
        print(json.dumps(main(PREQUENTIAL),allow_nan=False))
    elif sys.argv[1:]==["r200"]:
        print(json.dumps(main(RELATION),allow_nan=False))
    elif sys.argv[1:]==["r199"]:
        print(json.dumps(main(INNOVATION),allow_nan=False))
    elif sys.argv[1:]==["r198"]:
        print(json.dumps(main(MATRIXGP),allow_nan=False))
    elif sys.argv[1:]==["r197"]:
        print(json.dumps(main(FIELD_GP),allow_nan=False))
    elif sys.argv[1:]==["r196"]:
        print(json.dumps(main(FINITE_FIELD),allow_nan=False))
    elif sys.argv[1:]==["r195"]:
        print(json.dumps(main(PILOT),allow_nan=False))
    elif sys.argv[1:]==["r194"]:
        print(json.dumps(main(TEMPORAL),allow_nan=False))
    elif sys.argv[1:]==["r193"]:
        print(json.dumps(main(MATCHED),allow_nan=False))
    elif sys.argv[1:]==["r192"]:
        print(json.dumps(main(ORBITCOV),allow_nan=False))
    elif sys.argv[1:]==["r191"]:
        print(json.dumps(main(HAAR),allow_nan=False))
    elif sys.argv[1:]==["r190"]:
        print(json.dumps(main(BISPECTRUM),allow_nan=False))
    elif sys.argv[1:]==["r189"]:
        print(json.dumps(main(POOL),allow_nan=False))
    elif sys.argv[1:]==["r188"]:
        print(json.dumps(main(INTEGRAL),allow_nan=False))
    elif sys.argv[1:]==["r187"]:
        print(json.dumps(main(ENVELOPE_MEMORY),allow_nan=False))
    elif sys.argv[1:]==["r186"]:
        print(json.dumps(main(COHERENCE),allow_nan=False))
    elif sys.argv[1:]==["r185"]:
        print(json.dumps(main(TILT),allow_nan=False))
    elif sys.argv[1:]==["r184"]:
        print(json.dumps(main(CARRIER),allow_nan=False))
    elif sys.argv[1:]==["r183"]:
        print(json.dumps(main(OSCILLATOR),allow_nan=False))
    elif sys.argv[1:]==["r181"]:
        print(json.dumps(main(TRANSIENT),allow_nan=False))
    elif sys.argv[1:]==["r180","history"]:
        print(json.dumps(main(ERROR_SELECTION,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r180"]:
        print(json.dumps(main(ERROR_SELECTION),allow_nan=False))
    elif sys.argv[1:]==["r179"]:
        print(json.dumps(main(REPEATABILITY),allow_nan=False))
    elif sys.argv[1:]==["r178"]:
        print(json.dumps(main(SCATTER),allow_nan=False))
    elif sys.argv[1:]==["r177"]:
        print(json.dumps(main(DISJOINT),allow_nan=False))
    elif sys.argv[1:]==["r176"]:
        print(json.dumps(main(EXCLUDED_CLAIM),allow_nan=False))
    elif sys.argv[1:]==["r175","stability"]:
        print(json.dumps(main(CONDITIONAL_CHOICE,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r175"]:
        print(json.dumps(main(CONDITIONAL_CHOICE),allow_nan=False))
    elif sys.argv[1:]==["r174"]:
        print(json.dumps(main(ENROLLMENT_SELECTION),allow_nan=False))
    elif sys.argv[1:]==["r173","bounds"]:
        print(json.dumps(main(SHOT_SPREAD,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r173"]:
        print(json.dumps(main(SHOT_SPREAD),allow_nan=False))
    elif sys.argv[1:]==["r172","bounds"]:
        print(json.dumps(main(VIEW_CONDITIONAL,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r172"]:
        print(json.dumps(main(VIEW_CONDITIONAL),allow_nan=False))
    elif sys.argv[1:]==["r171","bounds"]:
        print(json.dumps(main(SCALE_PRIOR,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r171"]:
        print(json.dumps(main(SCALE_PRIOR),allow_nan=False))
    elif sys.argv[1:]==["r170"]:
        print(json.dumps(main(PROJECTED),allow_nan=False))
    elif sys.argv[1:]==["r169","matches"]:
        print(json.dumps(main(COUPLED,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r169"]:
        print(json.dumps(main(COUPLED),allow_nan=False))
    elif sys.argv[1:]==["r168"]:
        print(json.dumps(main(RENEWAL),allow_nan=False))
    elif sys.argv[1:]==["r167","bounds"]:
        print(json.dumps(main(PREDICTIVE_TAIL,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r167"]:
        print(json.dumps(main(PREDICTIVE_TAIL),allow_nan=False))
    elif sys.argv[1:]==["r166"]:
        print(json.dumps(main(THREE_STATE),allow_nan=False))
    elif sys.argv[1:]==["r165"]:
        print(json.dumps(main(COMPLEMENT),allow_nan=False))
    elif sys.argv[1:]==["r164","ranks"]:
        print(json.dumps(main(ALTERNATIVE,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r164"]:
        print(json.dumps(main(ALTERNATIVE),allow_nan=False))
    elif sys.argv[1:]==["r163","strata"]:
        print(json.dumps(main(NOMINATION,flow=True),allow_nan=False))
    elif sys.argv[1:]==["r163"]:
        print(json.dumps(main(NOMINATION),allow_nan=False))
    elif sys.argv[1:]==["r162"]:
        print(json.dumps(main(ASSIGNMENT),allow_nan=False))
    elif sys.argv[1:]==["r161"]:
        print(json.dumps(main(ANCHORS),allow_nan=False))
    elif sys.argv[1:]==["r160"]:
        print(json.dumps(main(PAGR),allow_nan=False))
    elif sys.argv[1:]==["r159","flow"]:
        print(json.dumps(main(FACTORIZED,flow=True),allow_nan=False))
    else:
        print(json.dumps(main(paths[tuple(sys.argv[1:])]),allow_nan=False))
