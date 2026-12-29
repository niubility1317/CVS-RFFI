import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_random_effects as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_149.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_gaussian_ratio_matches_conditional_density():
    rng=np.random.default_rng(149)
    for k in [1,4,5]:
        for lam in [0.,.01,1.,20.]:
            m0,q=rng.normal(size=2)
            link,quad,c=m.coefficients(lam,m0,k)
            cov=np.array([[1.+lam,lam],[lam,lam+1./k]])
            x=np.array([q,m0])
            null=np.diag(cov.diagonal())
            expected=.5*(np.log(np.linalg.det(null)/np.linalg.det(cov))
                         +x@(np.linalg.inv(null)-np.linalg.inv(cov))@x)
            assert q*link+q*q*quad+c==pytest.approx(expected,abs=1.e-12)


def test_leave_device_out_population_and_matched_controls():
    rng=np.random.default_rng(149)
    x=rng.normal(size=(26,13))
    K=x@x.T
    z=rng.normal(size=(26,*m.SHAPE))+1j*rng.normal(size=(26,*m.SHAPE))
    y=m.cond.witness(z)
    model=m.Evidence(K[:24,:24],y[:24],4)
    baseline=m.prev.Evidence(K[:24,:24],y[:24],4)
    scores=model.score(K[24:,:24],y[24:])
    ref=baseline.score(K[24:,:24],y[24:])
    np.testing.assert_allclose(scores[:,:,:3],ref[:,:,[0,1,m.prev.DIRECT.index("tangent")]],atol=1.e-10)
    np.testing.assert_allclose(scores[:,:,3],scores[:,:,10:13].sum(2))
    change=y.copy()
    change[:4]=y[4:8]
    changed=m.Evidence(K[:24,:24],change[:24],4)
    original,other=model.plans[0][0],changed.plans[0][0]
    np.testing.assert_allclose(original.lam,other.lam,atol=1.e-10)
    np.testing.assert_allclose(original.center,other.center,atol=1.e-10)
    assert not np.allclose(original.m,other.m)
    np.testing.assert_allclose(model.score(K[24:25,:24],y[24:25]),scores[:1],atol=1.e-8)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(149)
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
