import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_directional as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_136.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_directional_coordinates_and_normalizer():
    rng=np.random.default_rng(9)
    z=rng.normal(size=(8,*m.SHAPE))+1j*rng.normal(size=(8,*m.SHAPE))
    p=m.prev.witness(z).reshape(8,80,4)
    u=m.sphere(p)
    np.testing.assert_allclose(m.prev.sq(u),1.,atol=1.e-12)
    np.testing.assert_allclose(m.prev.sq(u[:4]-u[4:]),2*m.prev.sq(p[:4]-p[4:]),atol=1.e-12)
    t=np.array([0.,1.e-12,.1,1.,32.])
    v,w=np.polynomial.legendre.leggauss(96)
    np.testing.assert_allclose(m.log_volume(t),np.log(np.exp(t[:,None]*v)@w/2),atol=1.e-12)
    np.testing.assert_allclose(m.vmf(u,u,u,t[-1]),0.)
    np.testing.assert_allclose(m.vmf(np.zeros_like(u),u,u*2,t[-1]),0.)


def test_penalized_concentration_and_paired_bands():
    from scipy.optimize import minimize_scalar
    rng=np.random.default_rng(8)
    u=m.base.unit(rng.normal(size=(30,80,3)))
    a=.6*u+.5*rng.normal(size=u.shape)
    b=.3*u+.3*rng.normal(size=u.shape)
    a[:,:5]*=-1
    b[:,:5]*=-1
    u[:,5:10]=0
    k=m.fit_strength(u,a,b,6,5)
    assert np.all(k[:10]==0)
    for j in (10,25,65):
        p=np.concatenate((a,b))[:,j:j+5]
        dot=(p*np.concatenate((u,u))[:,j:j+5]).sum(-1)
        def cost(t):
            return 6*(m.log_volume(t*np.linalg.norm(p,axis=-1))-t*dot).mean()+t
        expected=minimize_scalar(cost,bounds=(0.,6.),method="bounded").x
        assert k[j]==pytest.approx(expected,abs=1.e-5)
        assert np.all(k[j:j+5]==k[j])
    e=np.ones((1,80))
    g=e.copy()
    g[:,:5]=2.
    assert m.grouped(e,g,5)==pytest.approx(np.log(2.)/16.)
    assert m.grouped(e,g,5,True)>m.grouped(e,g,5)


def test_conditional_controls_and_missing_registration():
    rng=np.random.default_rng(15)
    x=rng.normal(size=(30,8))
    f=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    gram=x@x.T
    rule,_=m.calibrate(gram,f)
    prev,_=m.prev.calibrate(gram,f)
    np.testing.assert_allclose(rule[240:].reshape(2,-1)[:,:2],prev[:,[0,5]])
    with pytest.raises(ValueError):
        m.calibrate(gram,f[:,:4])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(136)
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
