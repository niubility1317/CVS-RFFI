import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_membership as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_153.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_member_normalization_and_true_exclusion():
    rng=np.random.default_rng(153)
    n=6
    sim=rng.normal(size=(3,n))
    s=rng.normal(size=(3,n,2))
    w=np.arange(1.,n+1)
    w/=w.sum()
    rule=np.r_[w,np.zeros(n*2),np.zeros(8)]
    a=m.membership(s,sim,rule)
    np.testing.assert_allclose(a[:,:,[0,1,2,3,4,6,8]],0.,atol=1.e-12)
    rule[-8:]=1.
    weights=m.rank_weights(sim)@w
    expected=weights*np.exp(s[:,:,1]-.5)
    actual=m.membership(s,sim,rule)
    np.testing.assert_allclose(actual[:,0,0],np.log(expected.sum(1)))
    for j in range(n):
        p=np.arange(n)!=j
        np.testing.assert_allclose(actual[:,j,6],np.log(expected[:,p].sum(1)/weights[:,p].sum(1)))
    changed=s.copy()
    changed[:,0]=1000.
    np.testing.assert_allclose(m.membership(changed,sim,rule)[:,0,6],actual[:,0,6])


def test_trial_positions_and_held_transmitter():
    rng=np.random.default_rng(55)
    X=rng.normal(size=(6,30,13))
    K=X@X.swapaxes(-1,-2)
    iq=rng.normal(size=(30,2,256))
    y=m.cond.witness(m.paired(iq,iq))
    folds=list(m.episodes(K,y))
    assert len(folds)==30
    b=y.copy()
    b[:5]*=5
    updated=next(m.episodes(K,b))
    for j in (0,1,3):
        np.testing.assert_allclose(folds[0][j],updated[j])
    assert not np.allclose(folds[0][2],updated[2])
    for positive,w,foreign,r in folds:
        assert positive.shape==foreign.shape==(5,2)
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_allclose(r.sum(0),1.)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(153)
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
        angular=m.angular.Model(bank,verifier.fields,verifier.stages[-1][1].rule[:m.angular.SIZE])
        scores=angular.margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        model=verifier.stages[-1][1]
        np.testing.assert_allclose(model.extra[:n].sum(),1.)
        table=m.combine(table,claims,scores,model,z[:,:6].mean(1))
        assert (table[:,:,m.ARMS.index(m.PRIMARY)]>=table[:,:,m.ARMS.index("locked_tangent")]).all()
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
