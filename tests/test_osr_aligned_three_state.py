import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_three_state as runner, three_state_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_166.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_mixture"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_support_roles_and_permutation_isolation():
    z=np.zeros((6,6,5))
    keep=np.arange(6)!=3
    x,w=m.episode(z,keep,3)
    np.testing.assert_allclose(w.sum(2),np.tile([.2,.8,1.],(3,1)))
    roles=w.reshape(3,3,6,5)
    assert not roles[:,:2,3].any() and not roles[:,2,keep].any()
    assert not np.diagonal(roles[:,1,keep],axis1=-2,axis2=-1).any()
    z=np.random.default_rng(166).normal(size=z.shape)
    order=np.array([3,1,4,0,2])
    np.testing.assert_allclose(m.features(z[:,:,order]),m.features(z)[:,order],atol=1.e-12)
    np.testing.assert_allclose(m.features(z)[:1],m.features(z[:1]))


def test_likelihood_ratio_coincides_with_normalized_posterior():
    rng=np.random.default_rng(166)
    from scipy.stats import multivariate_normal
    x=rng.normal(size=(9,5))
    mu=rng.normal(size=(3,5))
    A=rng.normal(size=(3,5,5))
    cov=A@A.swapaxes(1,2)+np.eye(5)
    p=.64
    f=m.densities(x,mu,cov)
    actual=m.posterior(f,p)
    compare=np.column_stack([multivariate_normal.pdf(x,m0,c) for m0,c in zip(mu,cov)])*[p,1.-p,1.]
    np.testing.assert_allclose(actual,compare/compare.sum(1,keepdims=True))
    np.testing.assert_allclose(m.combine(f,p)[0],np.log(actual[:,:2].sum(1)/actual[:,2]))
    np.testing.assert_allclose(m.posterior(f+10000,p),actual)
    mu[0]=mu[1]
    cov[0]=cov[1]
    np.testing.assert_allclose(m.combine(m.densities(x,mu,cov),p)[0],m.collapsed(x,mu,cov,p),atol=1.e-10)


def test_uninformative_views_are_finite_and_have_no_membership_advantage():
    x,w=m.episode(np.zeros((6,6,5)),np.arange(6)!=2,2)
    p,mu,cov=m.populations(x,w,.5)
    for j in range(3):
        score=m.combine(m.densities(x,mu[j],cov[j]),p[j])[0]
        np.testing.assert_allclose(score,0.,atol=1.e-10)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(166)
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
            for arm in (m.PRIMARY,"birth_uniform","always_merged","old_miss_guard"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
