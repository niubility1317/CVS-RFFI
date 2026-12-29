import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_choice as runner, choice_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_175.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_soft"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_mode_matches_independent_optimizer_and_posterior_is_positive():
    from scipy.optimize import minimize
    from scipy.special import softmax
    rng=np.random.default_rng(175)
    X=rng.normal(size=(25,11,2))
    y=rng.integers(11,size=25)
    w=np.array([1.,0.])
    S=np.array([[2.,.4],[.4,1.]])
    def reference(b):
        p=softmax(X@b,axis=1)
        return .5*(b-w)@S@(b-w)-np.log(p[np.arange(25),y]).sum()/5
    answer=minimize(reference,w,method="BFGS",tol=1.e-9)
    a,h=m.advance(X,y,w,S)
    np.testing.assert_allclose(a,answer.x,atol=1.e-6)
    assert np.linalg.eigvalsh(h-S).min()>0
    z=X.copy()
    z[:,:,1]=0.
    left,_=m.advance(z,y,w,np.eye(2))
    assert left[1]==0.


def test_centered_expected_shift_and_initial_weights():
    rng=np.random.default_rng(175)
    x=rng.normal(size=(8,11))
    y=rng.normal(size=(8,11))
    cut=np.zeros((41,3))
    cut[35:41]=np.r_[1.,0.,1.,0.,0.,1.,1.,0.,1.,0.,0.,1.,1.,0.,0.,0.,0.,0.].reshape(6,3)
    cut[10,0]=.4
    b,t=m.corrections(x,y,cut)
    for j in (1,2,3):
        np.testing.assert_allclose(b[:,0],b[:,j])
    np.testing.assert_allclose(np.mean(np.exp(t),axis=1),1.)
    assert (b[:,-1]<=.4).all()
    perm=rng.permutation(11)
    c,shift=m.corrections(1.4*x[:,perm]+.8,y[:,perm]+2.,cut)
    np.testing.assert_allclose(c,b,atol=1.e-10)
    np.testing.assert_allclose(shift,t[:,perm],atol=1.e-10)


def test_previous_forecast_is_made_before_arrival_fit():
    rng=np.random.default_rng(175)
    x=rng.normal(size=(11,5,16,320))
    a,init=m.choices(x[:6],None,None,None)
    cut=np.zeros((41,3))
    cut[35:]=a
    y=np.arange(25)%6
    _,one=m.choices(x,x[:6],y,cut)
    _,two=m.choices(x,x[:6],(y+1)%6,cut)
    assert init["before"]=={}
    for item in (one,two):
        assert item["before"]["soft"]==item["before"]["prior"]==item["before"]["full"]
    assert one["full"]!=two["full"]
    np.testing.assert_array_equal(cut[35:],a)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(175)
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
        assert len(set(m.ARMS))==len(m.ARMS)==215
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        if not old:
            np.testing.assert_array_equal(table[:,:,m.ARMS.index("shot_prior")],
                                          table[:,:,m.ARMS.index("shot_soft")])
        cut=anchors.cuts[-1]
        score=m.shot.shot_scores(anchors.raw[n],rows[-3:,:16],cut[:15])[0][:,:,0]
        np.testing.assert_allclose(table[:,:,m.ARMS.index("shot_paired")],score)
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_full_centered","floor_direct_mixed"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
