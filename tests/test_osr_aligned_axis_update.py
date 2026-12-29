import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_axis_update as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_147.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_axis_does_not_see_claim_or_future_samples():
    rng=np.random.default_rng(33)
    x=rng.normal(size=(16,2,40,3))
    idx=m.METRICS.index
    a,_,_=m.estimate(x,8,[6,11,16])
    x[8]+=9.
    np.testing.assert_array_equal(a,m.estimate(x,8,[6,11,16])[0])
    x[11:]-=10.
    b,_,_=m.estimate(x,8,[6,11,16])
    np.testing.assert_array_equal(a[[idx(k) for k in ("birth","first","prior","stable_prior")]],
                                  b[[idx(k) for k in ("birth","first","prior","stable_prior")]])
    assert not np.allclose(a[idx("tangent")],b[idx("tangent")])
    c,_,_=m.estimate(x[:11],8,[6,11])
    np.testing.assert_array_equal(c[idx("tangent")],b[idx("birth")])
    np.testing.assert_array_equal(c[idx("stable")],b[idx("stable_prior")])


def test_mean_shrinkage_and_known_axis_turn():
    x=np.zeros((11,2,40,3))
    x[:6,...,0]=1.
    x[6:,...,1]=1.
    _,angle,h=m.estimate(x,0,[6,11])
    np.testing.assert_allclose(angle,45.)
    assert np.all((h>0)&(h<1))
    x[6:,...,0]=-1.
    x[6:,...,1]=0.
    _,_,h=m.estimate(x,0,[6,11])
    np.testing.assert_array_equal(h,0.)


def test_current_score_bounds_and_axis_reopening():
    rng=np.random.default_rng(147)
    t=None
    index=m.ARMS.index
    for n in [6,11,16,26]:
        z=rng.normal(size=(8,n,len(m.MODES)))
        plane=rng.normal(size=(8,n))
        history=t
        t=m.update(history,plane,z)
        current=t[:,:,index("tangent_link")]
        score=t[:,:,index("axis_update")]
        assert np.all(score<=current+1.e-12)
        assert np.all(t[:,:,index("tighten_only")]<=t[:,:,index("locked_tangent")])
        assert np.all(t[:,:,index("locked_tangent")]<=t[:,:,index("relax_only")])
        k=0 if history is None else history.shape[1]
        np.testing.assert_array_equal(current[:,k:],score[:,k:])
        if k:
            old=t[:,:k,index("prior_shared_link")]
            expected=np.minimum(current[:,:k],history[:,:,index("axis_update")]+current[:,:k]-old)
            np.testing.assert_allclose(score[:,:k],expected,atol=1.e-12)
    assert m.revise(-.2,.3,-.1)>0.
    assert m.revise(-.2,.3,.3)==pytest.approx(-.2)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(147)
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
