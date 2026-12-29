import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_precision as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_145.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_complex_gaussian_direction_and_poisson_series():
    from scipy.stats import poisson
    lam=np.array([0.,1.e-9,1.e-4,.3,1.,3.,9.,40.])
    k=np.arange(200)
    target=poisson.pmf(k[None],lam[:,None])@(k/(k+2))
    np.testing.assert_allclose(m.attenuation(lam),target,rtol=1.e-11,atol=1.e-13)
    rng=np.random.default_rng(45)
    z=(rng.normal(size=(80000,2))+1j*rng.normal(size=(80000,2)))/np.sqrt(2.)
    z[:,0]+=np.sqrt(3.)
    y=m.base.project(z)
    assert (y[:,0]-y[:,1]).mean()==pytest.approx(target[5],abs=.008)


def test_reliability_noise_floor_weight_and_displacement():
    rng=np.random.default_rng(7)
    z=rng.normal(size=(4,2,40,2))+1j*rng.normal(size=(4,2,40,2))
    v=m.reliability(z)
    np.testing.assert_allclose(m.reliability(z*(2.+3.j)),v,atol=1.e-10)
    w=m.weights(v,v[0],v[1])
    np.testing.assert_allclose(w.sum(-1),40.)
    np.testing.assert_allclose(w[:,0],m.move(w[:,4]))
    assert w.min()>0
    z[:]=0
    assert not m.reliability(z).any()
    z[...,1]=3.
    assert np.all(m.reliability(z)==1.)


def test_wide_response_preserves_unweighted_projection():
    rng=np.random.default_rng(60)
    x=rng.normal(size=(29,9))
    g=x@x.T
    f=rng.normal(size=(29,*m.SHAPE))+1j*rng.normal(size=(29,*m.SHAPE))
    y=m.descriptor(f)
    e=m.Evidence(g[:24,:24],y[:24],4)
    control=m.prev.Regressors(g[:24,:24],m.prev.witness(f[:24]),4)
    old,_=control.score(g[24:,:24],m.prev.witness(f[24:]))
    new=e.score(g[24:,:24],y[24:])
    np.testing.assert_allclose(old[:,:,[0,5]],new[:,:,:2],atol=1.e-10)
    rho=y[24:,...,12]
    u=m.weights(rho,e.avg[1],e.other[1])[:,0]
    p,b,*_=control.predictions(g[24:,:24],1)
    def dist(a):
        return np.sum(u*m.prev.sq(y[24:,...,:4]-a.reshape(5,2,40,4)),axis=(1,2))
    np.testing.assert_allclose(m.logratio(dist(p),dist(b)),new[:,1,2])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(145)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        ids=list(range(5*previous,5*n))
        with pytest.raises(ValueError):
            verifier.register(bank,fields[5*previous:5*n],ids[::-1])
        verifier.register(bank,fields[5*previous:5*n],ids)
        previous=n
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        with pytest.raises(ValueError):
            m.prev.Bank.load(tmp_path/f"rule-{n}.npz",f)
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=verifier.stages[-1][1].margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.update(table,claims,scores)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
