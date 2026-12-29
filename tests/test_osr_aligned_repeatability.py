import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_repeatability as runner, repeatability_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_179.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_member"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_remove_all_claim_shots_and_anova_reference():
    from scipy.stats import f_oneway
    rng=np.random.default_rng(179)
    x=rng.normal(size=(2,30,18))
    q=rng.normal(size=(2,3,18))
    def measure(x,q):
        return m.measurements(q@x.swapaxes(1,2),x@x.swapaxes(1,2),5)
    t=measure(x,q)
    for j in (0,5):
        keep=np.arange(30)//5!=j
        s=x[:,keep,:]
        centered=q-s.mean(1,keepdims=True)
        z=(centered@s.swapaxes(1,2)).mean(0).reshape(3,5,5)
        expected=np.array([f_oneway(*v).statistic for v in z])
        np.testing.assert_allclose(5.*np.exp(t[:,j,2]),expected)
        changed=x.copy()
        changed[:,~keep,:]*=12.
        alt=measure(changed,q)
        np.testing.assert_allclose(t[:,j,[0,1,2,5,6]],alt[:,j,[0,1,2,5,6]])
        assert not np.allclose(t[:,j,3],alt[:,j,3])
    np.testing.assert_allclose(measure(x,q[:,:1]),t[:1])
    np.testing.assert_allclose(measure(x[:,::-1],q),t[:,::-1],atol=1.e-9)


def test_weighted_trials_force_wrong_name_and_balance_ties(monkeypatch):
    recorded=[]
    def probe(cross,gram,k):
        assert k==4 and not cross.any()
        x=np.zeros((6,5,7))
        # Determine the hidden group from the known loop order.
        h=len(recorded)%6
        others=np.delete(np.arange(6),h)
        x[:,:,0]=np.arange(6)[:,None]==others
        x[h,:,1]=1.
        recorded.append(h)
        return x
    monkeypatch.setattr(m,"measurements",probe)
    a,b=m.trials(np.eye(30,16*320).reshape(6,5,16,320))
    assert a.shape==(150,4,7) and b.shape==(30,5,7)
    assert not a.any() and np.all(b[:,:,1]==1)
    for kind in ('soft','strong','uniform'):
        center,slope,diff=m.model(a,b,kind)
        assert abs(center[1]-.5)<1.e-8 and abs(diff[1]+1)<1.e-8
        assert not slope.any()


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(179)
    p=frontend.parent
    rows=rng.normal(size=(58,p.DEPTH,320)).astype("f")*.02
    for j,width in six.band.branch.w.VIEWS:
        rows[:,j,width:]=0.
    fields=frontend.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    anchors=m.Bank()
    ref=frontend.Bank()
    old=0
    last=None
    for n in (6,11):
        sl=slice(5*old,5*n)
        ref.register(rows[sl],fields[sl],list("abcdefghijk"[old:n]),list(range(5*old,5*n)),
                     space=frontend.INPUT,params=None if old else dict(table=rng.normal(size=(4,139))*.01))
        anchors.bind_support(ref)
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space,
                              proposals=rng.integers(old,size=5*(n-old)) if old else None)
        assert info["trials"]==[n*5*(n-1),n*5,n*5*(n-1)]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        with np.load(f,allow_pickle=False) as state:
            assert not any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m,probe=rows[-3:,:16])
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_legacy")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        assert len(set(m.ARMS))==len(m.ARMS)==217
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        col=lambda key:table[:,:,m.ARMS.index(key)]
        np.testing.assert_allclose(col("shot_member"),col("shot_out")+col("shot_other"))
        np.testing.assert_allclose(col("shot_dual"),np.maximum(col("shot_other"),col("shot_out")))
        np.testing.assert_allclose(col("shot_arrival")[:,:old or n],col("shot_out")[:,:old or n])
        if old:
            np.testing.assert_allclose(col("shot_arrival")[:,old:],col("shot_member")[:,old:])
        assert info['repeatability']['known']==5*n*(n-1)
        original=m.previous.contrasts(anchors.raw[n],rows[-3:,:16],z,anchors.cuts[-1][:42])[0]
        np.testing.assert_allclose(col("shot_out"),original[:,:,m.previous.KINDS.index('out')])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_arrival","floor_direct_dual"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
