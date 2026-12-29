import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_influence as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_156.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","member_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_removed_log_evidence_matches_exact_share_and_survives_near_singleton():
    rng=np.random.default_rng(156)
    z=rng.normal(size=(12,6,2))
    weights=m.rank_weights(rng.integers(0,3,(12,6)))[:,:,0]
    result=m.leave_one(z,weights)
    p=np.exp(z)/np.exp(z).sum(1,keepdims=True)
    expected=np.log(np.exp(z).mean(1))+np.log1p(-(p*weights[:,:,None]).sum(1))-np.log(5./6)
    np.testing.assert_allclose(result,expected,atol=1.e-12)
    z=np.zeros_like(z)
    z[:,0]=2000.
    np.testing.assert_allclose(m.leave_one(z,np.eye(6)[np.zeros(12,int)]),0.,atol=1.e-12)


def test_controlled_deletion_and_intersection():
    rng=np.random.default_rng(156)
    n=6
    s=rng.normal(size=(8,n,2))
    z=rng.normal(size=(8,6,n))
    rule=np.r_[np.ones(n)/n,rng.normal(size=(n,2)).ravel(),.2,.4,3.,2.,.1,.2,1.,2.]
    x=m.scores(s,z,rule)
    col=lambda k:x[:,:,m.DELETIONS.index(k)]
    np.testing.assert_allclose(col("clipped"),np.minimum(col("nonleading"),col("all_views")))
    top=z.mean(1).argmax(1)
    np.testing.assert_allclose(col("drop_claim")[np.arange(8),top],col("nonleading")[:,0])
    np.testing.assert_allclose(col("all_views"),.5*(col("all_conditional")+m.prev.membership(
        s,z.mean(1),rule)[:,:,m.prev.POOLS.index("flat")]))
    order=rng.permutation(n)
    np.testing.assert_allclose(m.scores(s[:,order],z[:,:,order],rule),x[:,order],atol=1.e-11)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(156)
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
        table=m.combine(table,claims,scores,model,z[:,:6])
        assert (table[:,:,m.ARMS.index(m.PRIMARY)]>=table[:,:,m.ARMS.index("locked_tangent")]).all()
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            for k in (m.PRIMARY,"locked_nonleading","locked_all_views","locked_drop_claim"):
                obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE,arm=k)
                assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(k)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
