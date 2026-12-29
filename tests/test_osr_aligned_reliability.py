import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_reliability as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_144.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_true_wrong_unknown_and_equal_probe_masses():
    n=6
    bank=np.zeros((n,5,n,n-1,2))
    for removed in range(n):
        names=np.delete(np.arange(n),removed)
        for f in range(5):
            bank[removed,f,:,:,0]=5*np.r_[names,removed][:,None]+f
            bank[removed,f,:,:,1]=names
    rng=np.random.default_rng(23)
    p=rng.dirichlet(np.ones(n-1),size=(n,5,n))
    q=np.repeat(np.arange(5*n).reshape(n,5,1),6,axis=2)
    h,b,u,a,wh,wm=m.samples(bank,p,q)
    np.testing.assert_array_equal(h[:,0],u[:,0])
    np.testing.assert_array_equal(h[:,0],a[:,0])
    np.testing.assert_array_equal(b,u)
    assert (h[:,0]//5==h[:,1]).all() and (b[:,0]//5!=b[:,1]).all()
    for w in (wh,wm):
        np.testing.assert_allclose(np.bincount(h[:,0].astype(int),weights=w),1./(5*n))


def test_quality_has_no_independent_logit_and_pair_is_linear():
    rng=np.random.default_rng(2)
    a,b=[rng.normal(size=(37,2)) for _ in range(2)]
    q=rng.normal(size=(37,6))
    np.testing.assert_array_equal(m.design(a*0,q),0.)
    np.testing.assert_allclose(m.design(a,q)-m.design(b,q),m.design(a-b,q),atol=1.e-12)
    n=6
    z=rng.normal(size=(n,5,n,n-1,2))
    p=np.full(z.shape[:-1],1./(n-1))
    coef,_,_,_=m.fit(z,p,np.zeros((6,5,6)))
    np.testing.assert_allclose(coef[0],coef[1])


def test_recover_direction_when_signal_flips_with_quality():
    rng=np.random.default_rng(144)
    q=rng.normal(size=(100,6))
    d=m.design(np.column_stack((q[:,2],np.zeros(100))),q)
    uniform=np.full(100,.01)
    coef=m.learn(d,d,uniform,uniform,20,.5,np.arange(14))
    plain=m.learn(d,d,uniform,uniform,20,.5,np.arange(2))
    assert coef[4]>0 and (d@coef>0).mean()>.8
    assert (d@coef>0).mean()>(d@plain>0).mean()


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(144)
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
