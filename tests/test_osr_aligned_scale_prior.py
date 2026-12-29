import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_scale_prior as runner, scale_prior_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_171.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_add_conjugate"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_direct_scale_marginal_and_fixed_scale():
    from scipy.integrate import quad
    from scipy.stats import multivariate_normal
    rng=np.random.default_rng(171)
    for n in (6,11,26):
        s2=3.5
        x=rng.normal(size=n)
        lr=(x*np.sqrt(s2)-.5*s2)[None]
        gauss=multivariate_normal(cov=np.eye(n)+np.ones((n,n)))
        alt=np.eye(n)[0]*np.sqrt(s2)
        # Direct likelihoods in log-sigma coordinates, with the same prior on each side.
        def integral(mu):
            return quad(lambda t:np.exp(gauss.logpdf(x*np.exp(-t)-mu)-(n+4)*t-2*np.exp(-2*t)),
                        -6.,6.,epsabs=1.e-60,epsrel=1.e-11)[0]
        h=m.scores(lr,s2)[0,0]
        assert h[m.KINDS.index("conjugate")]==pytest.approx(np.log(integral(alt)/integral(0.)),abs=1.e-8)
        assert h[m.KINDS.index("location")]==pytest.approx(gauss.logpdf(x-alt)-gauss.logpdf(x))


def test_nuisance_limits_and_permutation():
    rng=np.random.default_rng(171)
    x=rng.normal(size=(7,11))
    v=m.scores(x,3.)
    np.testing.assert_allclose(v[:,:,m.KINDS.index("radial")],m.integrated(x,3.,0.,0.),atol=1.e-10)
    np.testing.assert_allclose(v[:,:,m.KINDS.index("flat")],m.integrated(x+13.,3.,0.,4.),atol=1.e-10)
    np.testing.assert_allclose(m.integrated(x,0.,1.,4.),0.)
    perm=rng.permutation(11)
    np.testing.assert_allclose(m.scores(x[:,perm],3.),v[:,perm],atol=1.e-10)
    assert np.isfinite(m.scores(np.zeros_like(x),0.)).all()
    with pytest.raises(ValueError):
        m.integrated(x,2.,1.,-1.)


def test_member_and_reentry_isolation():
    rng=np.random.default_rng(171)
    c,r,lr=rng.normal(size=(3,5,11))
    h,loc,gate=m.local(c,r,lr,2.)
    np.testing.assert_allclose(loc[:,:,m.LINKS.index("difference"),m.KINDS.index("absolute")],
                               np.maximum(c,np.tanh(.5*r)))
    assert np.array_equal(gate>=0,(c[:,:,None]>=0)&(h>=np.log(11)))
    assert (loc[:,:,:2,:]>=np.tanh(.5*r[:,:,None,None])).all()


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(171)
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
        assert len(set(m.ARMS))==len(m.ARMS)==166
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_gate_conjugate")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_absolute","live_common_center","floor_gate_radial"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
