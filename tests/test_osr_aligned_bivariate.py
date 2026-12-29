import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_bivariate as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_138.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_likelihood_decomposition_and_sign():
    from scipy.stats import multivariate_normal,norm
    rng=np.random.default_rng(138)
    q=rng.normal(size=(30,2))
    mu=np.array([[.4,-.2],[.1,.3]])
    cov=np.array([[[2.,-.8],[-.8,1.]],[[.7,.4],[.4,.6]]])
    scores=m.ratios(q,mu,cov)
    full=np.subtract(*[multivariate_normal.logpdf(q,mu[i],cov[i]) for i in range(2)])
    other=np.subtract(*[norm.logpdf(q[:,1],mu[i,1],np.sqrt(cov[i,1,1])) for i in range(2)])
    np.testing.assert_allclose(scores[:,4],full)
    np.testing.assert_allclose(scores[:,6],full-other)
    np.testing.assert_allclose(scores[:,3],scores[:,1]+other)
    no_corr=cov*np.eye(2)
    diagonal=m.ratios(q,mu,no_corr)
    for j in (3,5):
        np.testing.assert_allclose(diagonal[:,j],diagonal[:,4])
    np.testing.assert_allclose(diagonal[:,1],diagonal[:,6])
    zeros=np.zeros((2,2))
    signs=m.ratios(np.array([[1.,1.],[1.,-1.]]),zeros,cov)
    np.testing.assert_allclose(signs[:,4],signs[::-1,5])


def test_whole_device_removed_and_position_isolation():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(30,9))
    y=rng.normal(size=(30,2,40,4))
    def episode():
        return m.episode(x@x.T,y,6,2,1)
    p=episode()
    x[10:15]+=1.
    y[10:15]+=.3
    q=episode()
    np.testing.assert_allclose(p[0],q[0])
    assert not np.allclose(p[1],q[1])
    x[1]+=4.
    y[1]+=3.
    t=episode()
    np.testing.assert_allclose(t[1],q[1])
    np.testing.assert_allclose(t[0,1:],q[0,1:])
    assert not np.allclose(t[0,0],q[0,0])


def test_finite_tied_pairs_and_control_calibration():
    mu,cov=m.moments(np.ones((30,2,5,2)),6)
    assert (np.linalg.eigvalsh(cov)>0).all()
    np.testing.assert_allclose(m.ratios(np.ones((2,2)),mu,cov)[:,1:],0.)
    rng=np.random.default_rng(51)
    x=rng.normal(size=(30,8))
    f=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    rule,info=m.calibrate(x@x.T,f)
    old,_=m.prev.calibrate(x@x.T,f)
    assert info['episodes']==30
    np.testing.assert_allclose(rule[12:].reshape(2,-1)[:,:5],old[:,[0,1,2,3,6]])
    with pytest.raises(ValueError):
        m.calibrate(x@x.T,f[:,:4])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(138)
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
