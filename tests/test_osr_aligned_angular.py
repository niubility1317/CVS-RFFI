import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_angular as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_150.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


@pytest.mark.parametrize("d",[6,120,240])
def test_radial_integral_against_adaptive_reference(d):
    from scipy.integrate import quad
    from scipy.special import gammaln
    values=np.array([-100.,-20.,-.3,0.,1.,15.,100.])
    for t,v in zip(values,m.log_chi_mgf(values,d)):
        r=(t+np.sqrt(t*t+4*(d-1)))/2.
        logp=lambda z:(d-1)*np.log(z)+z*(t-z*.5)
        f=lambda z:np.exp(logp(z)-logp(r))
        total=quad(f,0.,r,epsabs=1.e-12)[0]+quad(f,r,np.inf,epsabs=1.e-12)[0]
        expected=logp(r)+np.log(total)-((d/2.-1.)*np.log(2.)+gammaln(d/2.))
        assert v==pytest.approx(expected,rel=1.e-11,abs=1.e-9)


def test_global_and_local_positive_scale_invariance():
    rng=np.random.default_rng(150)
    q=rng.normal(size=(9,40,6))
    lam=rng.uniform(0.,3.,(40,6))
    mu=rng.normal(size=(40,6))
    a=m.angular(q,lam,mu,5)
    np.testing.assert_allclose(a[:,0],a[:,1]+a[:,2])
    np.testing.assert_allclose(m.angular(q*np.geomspace(.01,100.,9)[:,None,None],lam,mu,5),a,atol=1.e-10)
    np.testing.assert_allclose(m.angular(q*rng.uniform(.1,10.,(9,40,1)),lam,mu,5,local=True),
                               m.angular(q,lam,mu,5,local=True),atol=1.e-10)
    np.testing.assert_allclose(m.angular(q,lam*0,mu,5),0,atol=1.e-10)
    np.testing.assert_allclose(m.angular(q*0,lam,mu,5),0)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(150)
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
