import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_alternate as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_141.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_exclude_claim_and_break_correspondence_exactly():
    rng=np.random.default_rng(5)
    x=rng.normal(size=(3,6,3))
    a=m.alternate(x)
    for j in range(6):
        t,r,b=np.delete(x,j,axis=1).transpose(2,0,1)
        p=np.exp(.5*(r+b))
        p/=p.sum(1,keepdims=True)
        s=np.exp(t)
        np.testing.assert_allclose(a[:,j,1],np.log((s*p).sum(1)))
        np.testing.assert_allclose(a[:,j,2],np.log((p*(s.sum(1,keepdims=True)-s)).sum(1)/4))
        modified=x.copy()
        modified[:,j]+=500.
        np.testing.assert_allclose(m.alternate(modified)[:,j],a[:,j])
    x[0]*=1.e4
    assert np.isfinite(m.alternate(x)).all()


def test_counterfactual_same_packet_same_wrong_name():
    n=6
    shape=(n,5,n,n-1,len(m.MODES))
    grid=np.zeros(shape)
    for h in range(n):
        keep=np.delete(np.arange(n),h)
        for f in range(5):
            train,test=m.episode_indices(n,h,f)
            assert not set(train).intersection(test)
            assert h not in train//5
            grid[h,f,:,:,0]=test[:,None]
            grid[h,f,:,:,1]=keep
            grid[h,f,:,:,2]=h
    rng=np.random.default_rng(58)
    p=rng.dirichlet(np.ones(n-1),size=(n,5,n))
    absent,present,w=m.paired_trials(grid,p)
    np.testing.assert_array_equal(absent[:,:2],present[:,:2])
    assert np.all(absent[:,0]//5==absent[:,2])
    assert np.all(present[:,0]//5!=present[:,2])
    assert np.all(absent[:,0]//5!=absent[:,1])
    assert np.all(present[:,2]!=present[:,1])
    np.testing.assert_allclose(np.bincount(absent[:,0].astype(int),weights=w),1./(5*n))


def test_preserve_acceptances_and_no_same_name_reopening():
    rng=np.random.default_rng(141)
    table=None
    for n in (6,11,16,26):
        x=rng.normal(size=(15,n,5+len(m.MODES)))
        plane=rng.normal(size=(15,n))
        prev=table
        table=m.update(prev,plane,x)
        for name in m.MODES:
            k=m.ARMS.index("locked_"+name)
            assert np.all(table[:,:,k]>=table[:,:,m.ARMS.index("locked_conditional")])
            if prev is not None:
                assert np.all(table[:,:prev.shape[1],k]<=prev[:,:,k])
        # A prior alternative can cover a prior rejection even if the latest
        # alternative is weak, so the two policies have no total ordering.
        expected=np.maximum(table[:,:,m.ARMS.index("locked_conditional")],
                            np.tanh(.5*x[:,:,5+m.CONFIRM]))
        np.testing.assert_allclose(table[:,:,m.ARMS.index("current_confirmed")],expected)
    gaps=table[:,:,-1]-table[:,:,m.ARMS.index(m.PRIMARY)]
    assert gaps.min()<0<gaps.max()


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(141)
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
