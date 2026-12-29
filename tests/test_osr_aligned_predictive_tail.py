import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_predictive_tail as runner, predictive_tail_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_167.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_student"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_normalization_and_background_against_direct_densities():
    from scipy.stats import multivariate_t,multivariate_normal
    rng=np.random.default_rng(167)
    x=rng.normal(size=(21,5))
    A=rng.normal(size=(3,5,5))
    mu=rng.normal(size=(3,5))
    cov=A@A.swapaxes(1,2)+np.eye(5)
    prior=.63
    n=16
    values=m.robust(x,mu,cov,prior,n)
    g=np.stack([multivariate_normal.pdf(x,u,c) for u,c in zip(mu,cov)],axis=1)
    t=np.stack([multivariate_t.pdf(x,u,c,df=4) for u,c in zip(mu,cov)],axis=1)
    center,scale=m.pooled(mu,cov,prior)
    bg=multivariate_t.pdf(x,center[0],scale[0],df=4)[:,None]
    def ratio(p):
        return np.log((prior*p[:,0]+(1.-prior)*p[:,1])/p[:,2])
    np.testing.assert_allclose(values[:,0],ratio(t),atol=1.e-10)
    np.testing.assert_allclose(values[:,6],ratio(n*g+bg),atol=1.e-10)
    np.testing.assert_allclose(values[:,7],np.log((g[:,0]*prior+g[:,1]*(1-prior))*(n+1)/(n*g[:,2]+bg[:,0])))
    assert (abs(values[:,6])<=abs(ratio(g))+1.e-10).all()
    assert np.isfinite(m.robust(x*1.e4,mu,cov,prior,n)).all()


def test_no_information_and_control_reproduction():
    x=np.zeros((4,5))
    mu=np.ones((3,5))
    cov=np.stack([np.eye(5)]*3)
    a=m.robust(x,mu,cov,.5,6)
    np.testing.assert_allclose(a[:,:7],0.,atol=1.e-10)
    rng=np.random.default_rng(167)
    support=rng.normal(size=(6,30,36))
    cut,_=m.Bank.fit(support@support.swapaxes(1,2),0)
    z=rng.uniform(-.5,.5,size=(5,6,6))
    raw=m.model.Bank.evidence(z,None,0,cut)
    extra=m.Bank.evidence(z,None,0,cut)
    for k in m.MODES[:7]:
        np.testing.assert_array_equal(raw[:,:,m.model.MODES.index(k)],extra[:,:,m.MODES.index(k)])
    np.testing.assert_allclose(extra[:1],m.Bank.evidence(z[:1],None,0,cut),atol=1.e-10)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(167)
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
        if old:
            assert np.all(table[:,:old,-len(m.RULES):]<=last[:,:,-len(m.RULES):])
        else:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index("locked_clipped")])
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","always_shared","old_foreign_t"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
