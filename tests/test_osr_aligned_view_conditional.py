import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_view_conditional as runner, view_conditional_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_172.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_conditional"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_conditional_equals_joint_minus_nominee_likelihood():
    from scipy.stats import multivariate_normal,norm
    rng=np.random.default_rng(172)
    z=rng.normal(size=(31,6))
    x=np.column_stack((z,np.ones(len(z))))
    B=rng.normal(size=(2,6,6))
    C=B@B.swapaxes(1,2)+np.eye(6)
    means=rng.normal(size=(2,6))
    w=rng.normal(size=6)
    a,b=list(zip(means,C))
    alpha=.37
    delta,residual,scalar=m.forms(a,b,w,alpha)
    value=lambda q:np.einsum("bi,ij,bj->b",x,q,x)
    def reference(i):
        cov=(1-alpha)*C[i]+alpha*C.mean(0)+np.eye(6)*np.trace(C.mean(0))*1.e-6/6
        full=multivariate_normal.logpdf(z,mean=means[i],cov=cov)
        raw=norm.logpdf(z@w,means[i]@w,np.sqrt(w@cov@w))
        return full,raw
    joint,one=np.subtract(reference(0),reference(1))
    np.testing.assert_allclose(value(delta),joint-one,atol=1.e-9)
    np.testing.assert_allclose(value(scalar),one,atol=1.e-9)
    np.testing.assert_allclose(m.forms(a,b,-2*w,alpha)[0],delta,atol=1.e-10)
    v=C.mean(0)+np.eye(6)*np.trace(C.mean(0))*1.e-6/6
    np.testing.assert_allclose(residual[:,:6]@v@w,0.,atol=1.e-10)


def test_shared_covariance_removes_disagreement_and_fixed_nomination_can_differ():
    w=np.eye(6)[0]
    p=(w,np.eye(6))
    q=(np.zeros(6),np.diag([1.,4.,1.,1.,1.,1.]))
    assert np.linalg.norm(m.forms(p,q,w,1.)[0])<1.e-10
    delta=m.forms(p,q,w,0.)[0]
    a=np.r_[w,1.]
    b=a.copy()
    b[1]=4.
    assert a[0]==b[0] and a@delta@a>0.>b@delta@b
    z=np.ones((6,30,30))
    cut,_=m.calibrate(z,0)
    assert np.isfinite(cut).all()


def test_view_exchange_and_batch_independence():
    rng=np.random.default_rng(172)
    x=rng.normal(size=(6,30,35))
    K=x@x.swapaxes(1,2)
    z=rng.normal(size=(5,6,6))
    def terms(K,z):
        cut,_=m.calibrate(K,0)
        lr=m.Bank.evidence(z,None,0,cut)[:,:,2]
        aux,_,_=m.local(lr,lr,lr,z,cut)
        return aux
    perm=rng.permutation(6)
    np.testing.assert_allclose(terms(K,z),terms(K[perm],z[:,perm]),atol=1.e-8)
    np.testing.assert_allclose(terms(K,z)[-1:],terms(K,z[-1:]),atol=1.e-10)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(172)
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
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space)
        assert info["trials"]==[n*5*(n-1),n*5,n*5*(n-1)]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        with np.load(f,allow_pickle=False) as state:
            assert not any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m)
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_legacy")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        assert len(set(m.ARMS))==len(m.ARMS)==153
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_top","floor_direct_residual"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
