import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_cohort as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_137.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_cross_name_innovation_matches_direct_regressions():
    rng=np.random.default_rng(137)
    k,n=5,8
    raw=rng.normal(size=(k,n,n))+rng.normal(size=(k,n,1))
    fit=m.Cohort(raw)
    delta=raw.mean(0)-raw.mean((0,1))
    ridge=np.eye(n-1)*np.trace(fit.within)/n
    for j in range(n):
        keep=np.arange(n)!=j
        cov=fit.within[np.ix_(keep,keep)]+ridge
        beta=np.linalg.solve(cov,fit.within[keep,j])
        np.testing.assert_allclose(-fit.coef[keep,j],beta)
        np.testing.assert_allclose(fit.other[keep,j],np.linalg.solve(cov,delta[j,keep]))
        assert fit.coef[j,j]==1 and fit.other[j,j]==0
        np.testing.assert_allclose(np.sort(fit.coef[keep,j]),np.sort(fit.rotated[keep,j]))


def test_single_row_invariance_and_shared_noise():
    rng=np.random.default_rng(31)
    n=12
    a=rng.normal(size=(5,n,1))+.05*rng.normal(size=(5,n,n))
    fit=m.Cohort(a)
    v=np.zeros((60,n,len(m.prev.MODES)))
    v[:,:,5]=a.reshape(-1,n)
    w=np.ones(v.shape[:2])
    t=fit.score(v,w)
    np.testing.assert_allclose(t[:1],fit.score(v[:1],w[:1]),atol=1.e-12)
    assert t[:,:,6].std()<.2*t[:,:,3].std()
    assert t[:,:,8].std()>t[:,:,3].std()
    for j in range(n):
        np.testing.assert_allclose(t[:,j,5],t[:,j,3]-np.delete(t[:,:,3],j,axis=1).max(1))
    v[:,4,5]+=10.
    s=fit.score(v,w)
    np.testing.assert_allclose(s[:,4,11],t[:,4,11])
    np.testing.assert_allclose(s[:,4,6]-t[:,4,6],10.)


def test_outer_probes_do_not_enter_their_cohort():
    rng=np.random.default_rng(61)
    x=rng.normal(size=(30,7))
    q=rng.normal(size=(30,*m.SHAPE))+1j*rng.normal(size=(30,*m.SHAPE))
    def first():
        g,y,v,_=next(m.positions(x@x.T,m.prev.witness(q),6,5))
        return m.cohort(g,y,6,4),v
    a,raw=first()
    x[::5]+=10.
    q[::5]+=3.
    b,other=first()
    assert not np.allclose(raw,other)
    np.testing.assert_allclose(a.center,b.center)
    np.testing.assert_allclose(a.coef,b.coef)


def test_conditional_controls_and_missing_registration():
    rng=np.random.default_rng(15)
    x=rng.normal(size=(30,8))
    f=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    gram=x@x.T
    rule,_=m.calibrate(gram,f)
    prev,_=m.prev.calibrate(gram,f)
    np.testing.assert_allclose(rule[:,:2],prev[:,[0,5]])
    with pytest.raises(ValueError):
        m.calibrate(gram,f[:,:4])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(137)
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
